import asyncio
import hashlib
import hmac
import mimetypes
import os
import re
import secrets
import shutil
import struct
import time
from base64 import b64decode
from pathlib import Path
from uuid import UUID, uuid4
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.security.utils import get_authorization_scheme_param
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (BLOCK_SECONDS, CRISPER_LANGUAGES, CRISPER_SOURCES, LANGUAGES, LEGACY_SOURCES,
                     PAGE_SIZE, PART_BYTES, SPEECH_LANGUAGES, UPLOADS, WORK)
from .session import COOKIE, expires_at, remember
from .storage import UploadReader, read_json, write_bytes, write_json


class NewJob(BaseModel):
    task: Literal["subtitles", "translate-srt", "isolate"] = "subtitles"
    name: str = Field(min_length=1, max_length=512)
    size: int = Field(gt=0)
    indexedAudio: bool = False
    directAudio: bool = False
    audioName: str | None = Field(default=None, min_length=1, max_length=520)
    sourceBytes: int | None = Field(default=None, gt=0)
    audioOffset: float = Field(default=0, ge=0, allow_inf_nan=False)
    isolate: bool = False
    isolationPasses: int = Field(default=1, ge=1, le=3)
    speech: str = "auto"
    asrModel: Literal["firered", "crisper"] = "firered"
    crisperMode: Literal["intended", "verbatim"] | None = None
    target: str | None = None
    source: str = "auto"


class Translation(BaseModel):
    target: str
    source: str = "auto"


class Login(BaseModel):
    password: str = Field(max_length=512)


def check_languages(source, target, model="firered"):
    sources = CRISPER_SOURCES if model == "crisper" else LEGACY_SOURCES
    if (source != "auto" and source not in sources) or (target is not None and target not in LANGUAGES):
        raise HTTPException(422, "Choose a supported language.")


def make_app(uploads, work, spawn, call_state, assets=Path("/opt/studio"), *, cancel_call=None):
    api = FastAPI(docs_url=None, openapi_url=None, redoc_url=None)
    lock = asyncio.Lock()
    commit_lock = asyncio.Lock()
    upload_revision = committed_revision = 0

    async def flush_uploads():
        # A commit covers all writes completed before it began. Parts arriving
        # during it share the next commit. Every acknowledgement stays durable.
        nonlocal upload_revision, committed_revision
        upload_revision += 1
        requested = upload_revision
        async with commit_lock:
            if committed_revision < requested:
                snapshot = upload_revision
                await uploads.commit.aio()
                committed_revision = snapshot
    password = os.environ["STUDIO_PASSWORD"]
    if not password:
        raise ValueError("STUDIO_PASSWORD is empty")

    @api.middleware("http")
    async def authorize(req: Request, next_handler):
        scheme, value = get_authorization_scheme_param(req.headers.get("authorization"))
        try:
            supplied = b64decode(value, validate=True) if scheme.lower() == "basic" else b""
        except ValueError:
            supplied = b""
        expires = expires_at(req.cookies.get(COOKIE, ""), password)
        public = req.url.path in (
            "/login",
            "/api/session",
            "/login.js",
            "/studio.css",
            "/assets/geist.woff2",
            "/assets/subtitles.svg",
        )
        authenticated = expires > time.time() or hmac.compare_digest(
            supplied, ("studio:" + password).encode()
        )
        if not public and not authenticated:
            if req.method == "GET" and not req.url.path.startswith("/api/"):
                return RedirectResponse(
                    "/login?next=history" if req.url.path == "/history" else "/login"
                )
            return Response("Sign in to Quicksub", 401)
        if req.method not in ("GET", "HEAD") and req.headers.get("x-quicksub") != "studio":
            return Response("Missing studio request header", 403)
        response = await next_handler(req)
        if (
            expires > time.time()
            and expires - time.time() < 30 * 86400
            and req.url.path != "/api/session"
        ):
            remember(response, password)
        response.headers.update(
            {
                "Cache-Control": ("private, max-age=31536000, immutable"
                                  if req.url.path.startswith(("/assets/ffmpeg-0.12.10/", "/assets/mp4box-2.6.0/")) and response.status_code == 200
                                  else "private, max-age=86400" if req.url.path.startswith("/assets/") and response.status_code == 200
                                  else "private, no-cache" if req.url.path.endswith((".js", ".css"))
                                  else "no-store"),
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; media-src 'self' blob:; style-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            }
        )
        return response

    @api.get("/login")
    async def login_page():
        return FileResponse(assets / "login.html")

    @api.post("/api/session")
    async def login(body: Login):
        if not hmac.compare_digest(body.password.encode(), password.encode()):
            raise HTTPException(401, "Incorrect password.")
        response = Response(status_code=204)
        remember(response, password)
        return response

    @api.get("/history")
    async def history_page():
        return FileResponse(assets / "history.html")

    def meta(job_id):
        path = UPLOADS / str(job_id) / "job.json"
        if not path.is_file():
            raise HTTPException(404, "Job not found.")
        return read_json(path)

    async def save(job):
        write_json(UPLOADS / job["id"] / "job.json", job)
        await flush_uploads()

    def parts(job):
        return (job["size"] + PART_BYTES - 1) // PART_BYTES

    def receipts(job):
        folder = UPLOADS / job["id"] / "parts"
        return {
            int(p.stem): p.read_text()
            for p in folder.glob("*.sha256")
            if p.with_suffix(".part").is_file()
        }

    def track(job):
        reviewed = WORK / job["id"] / f"review-{job['source']}-{job['target']}"
        if (reviewed / "index.json").exists():
            return reviewed
        return WORK / job["id"] / f"tr-{job['source']}-{job['target']}"

    def isolated_ready(root, job):
        if not job.get("isolate") or not (root / "audio.json").is_file():
            return False
        blocks = read_json(root / "audio.json")["blocks"]
        folder = "voice48" if job.get("nativeIsolation") else "clean"
        return blocks > 0 and (root / folder / f"{blocks - 1}.pcm").is_file()

    def inspect(job, sidebar=False):
        root = WORK / job["id"]
        phase = "Uploading" if not job.get("token") else "Queued"
        status = {"stage": phase, "done": 0, "total": 0}
        if job.get("token"):
            path = root / "runs" / f"{job['token']}.json"
            if path.is_file():
                status = read_json(path)
        if job.get("cancelled"):
            status = {"stage": "Cancelled", "done": 0, "total": 0}
        if job.get("stopRequested"):
            status = {"stage": "Cancelling", "done": 0, "total": 0}
        if job.get("deleting"):
            status = {"stage": "Deletion pending", "done": 0, "total": 0}
        if sidebar:
            return {k: job[k] for k in ("id", "name", "created")} | {"progress": status}
        index_path = root / "original" / "index.json"
        original = read_json(index_path) if index_path.exists() else None
        active_index = track(job) / "index.json" if job["target"] else None
        translation = read_json(active_index) if active_index and active_index.is_file() else None
        translated = translation is not None
        tracks = []
        sources = ("auto", *CRISPER_SOURCES) if job.get("asrModel") == "crisper" else LEGACY_SOURCES
        for marker in sorted(root.glob("tr-*/index.json")):
            for source in sources:
                prefix = f"tr-{source}-"
                target = marker.parent.name.removeprefix(prefix)
                if marker.parent.name.startswith(prefix) and target in LANGUAGES:
                    entry = {"source": source, "target": target}
                    missing = read_json(marker).get("untranslated", 0)
                    if missing:
                        entry["untranslated"] = missing
                    tracks.append(entry)
                    break
        language = root / "language.json"
        media_name = job.get("audioName") or job["name"]
        mime = mimetypes.guess_type(media_name)[0] or ""
        manifest_path = root / "audio.json"
        pcm = manifest_path.is_file()
        manifest = read_json(manifest_path) if pcm else None
        direct = (mime.startswith("audio/") or media_name.lower().endswith(".m4a")) and not job.get("audioOffset")

        return {
            **job,
            "progress": status,
            "audioPreview": ("media" if direct else "media?pcm=true" if pcm else None),
            "pcmReady": pcm,
            "duration": manifest["samples"] / manifest["rate"] if manifest else None,
            "isolatedReady": isolated_ready(root, job),
            "original": original,
            "translated": translated,
            "untranslated": translation.get("untranslated", 0) if translated else 0,
            "tracks": tracks,
            "reviewed": translated and track(job).name.startswith("review-"),
            "language": read_json(language) if language.exists() else None,
        }

    async def status(job, sidebar=False):
        view = inspect(job, sidebar)
        phase = view["progress"]["stage"]
        if phase not in ("Complete", "Failed", "Uploading", "Deletion pending", "Cancelling", "Cancelled"):
            pointer = WORK / job["id"] / "runs" / f"{job['token']}.call.json"
            call = read_json(pointer) if pointer.exists() else job.get("call")
            error = await call_state(call) if call else None
            if not call and time.time() - job.get("submitted", 0) > 60:
                error = "Submission was interrupted."
            if error:
                await work.reload.aio()
                latest = inspect(job, sidebar)
                if latest["progress"]["stage"] in ("Failed", "Complete") or (
                    pointer.exists() and read_json(pointer) != call
                ):
                    return latest
                latest["progress"].update(stage="Failed", error=error)
                return latest
        return view

    async def submit(job, target, source):
        if job.get("deleting"):
            raise HTTPException(409, "This project is being deleted.")
        job.pop("cancelled", None)
        job.update(token=uuid4().hex, call=None, target=target, source=source, submitted=time.time())
        await save(job)
        call = await spawn(job.copy(), target, source, job["token"])
        job["call"] = call.object_id
        await save(job)
        return inspect(job)

    @api.get("/api/config")
    async def config():
        return {
            "languages": LANGUAGES,
            "speechLanguages": SPEECH_LANGUAGES,
            "crisperLanguages": CRISPER_LANGUAGES,
            "partBytes": PART_BYTES,
            "pageSize": PAGE_SIZE,
        }

    @api.get("/api/jobs")
    async def history(sidebar: bool = False):
        async with lock:
            await work.reload.aio()
            jobs = []
            for path in UPLOADS.glob("*/job.json"):
                job = read_json(path)
                try:
                    jobs.append(await status(job, sidebar))
                except HTTPException as error:
                    if error.status_code != 503:
                        raise
                    jobs.append(inspect(job, sidebar))
            return sorted(jobs, key=lambda job: job["created"], reverse=True)

    @api.post("/api/jobs", status_code=201)
    async def create(body: NewJob):
        if body.task == "translate-srt" and (not body.target or not body.name.lower().endswith(".srt")):
            raise HTTPException(422, "Choose an SRT file and a target language.")
        if body.task == "isolate":
            body.isolate, body.target = True, None
        elif body.task == "translate-srt":
            body.isolate = False
        if body.asrModel == "crisper":
            if body.task != "subtitles":
                raise HTTPException(422, "Choose a transcription model only for subtitle generation.")
            if body.speech != "auto" and body.speech not in CRISPER_LANGUAGES:
                raise HTTPException(422, "Unsupported CrisperWhisper speech language.")
            body.crisperMode = body.crisperMode or "intended"
        elif body.crisperMode is not None or body.speech not in SPEECH_LANGUAGES:
            raise HTTPException(422, "Unsupported FireRed transcription settings.")
        check_languages(body.source, body.target, body.asrModel)
        async with lock:
            job = dict(**body.model_dump(), id=str(uuid4()), created=time.time(), nativeIsolation=body.isolate)
            await save(job)
            return inspect(job)

    @api.get("/api/jobs/{job_id}")
    async def detail(job_id: UUID, firstPage: bool = False):
        async with lock:
            await work.reload.aio()
            view = await status(meta(job_id))
            if firstPage:
                view["firstCues"] = cue_rows(view, 0) if view["original"] and view["original"]["pages"] else []
            return view

    @api.get("/api/jobs/{job_id}/parts")
    async def uploaded(job_id: UUID):
        async with lock:
            return receipts(meta(job_id))

    @api.put("/api/jobs/{job_id}/parts/{index}")
    async def upload(job_id: UUID, index: int, request: Request):
        job = meta(job_id)
        if not 0 <= index < parts(job):
            raise HTTPException(416, "Invalid part number.")
        expected = min(PART_BYTES, job["size"] - index * PART_BYTES)
        data = bytearray()
        checksum = hashlib.sha256()
        async for buf in request.stream():
            if len(data) + len(buf) > expected:
                raise HTTPException(413, "Part exceeds its expected size.")
            data.extend(buf)
            checksum.update(buf)
        digest = checksum.hexdigest()
        if len(data) != expected or not secrets.compare_digest(
            digest, request.headers.get("x-content-sha256", "")
        ):
            raise HTTPException(422, "Upload checksum or length differs.")
        async with lock:
            current = meta(job_id)
            if current.get("token") or current.get("deleting"):
                raise HTTPException(409, "Upload is closed.")
            path = UPLOADS / str(job_id) / "parts" / f"{index:08d}.part"
            receipt = path.with_suffix(".sha256")
            if receipt.exists() and receipt.read_text() != digest:
                raise HTTPException(409, "This job contains a different file.")
            if not receipt.is_file() or not path.is_file():
                writing = asyncio.create_task(asyncio.to_thread(write_bytes, path, data))
                try:
                    await asyncio.shield(writing)
                except asyncio.CancelledError:
                    # Finish before releasing the lock to a retry or deletion.
                    await writing
                    raise
                write_bytes(receipt, digest.encode())
        await flush_uploads()
        return {"received": index}

    @api.post("/api/jobs/{job_id}/start")
    async def start(job_id: UUID):
        async with lock:
            job = meta(job_id)
            await work.reload.aio()
            if job.get("token"):
                current = await status(job)
                if current["progress"]["stage"] not in ("Failed", "Cancelled"):
                    return current
            folder = UPLOADS / job["id"] / "parts"
            files = {p.name for p in folder.iterdir()} if folder.exists() else set()
            if not all(
                f"{i:08d}.part" in files and f"{i:08d}.sha256" in files for i in range(parts(job))
            ):
                raise HTTPException(409, "Upload is incomplete.")
            return await submit(job, job["target"], job["source"])

    @api.post("/api/jobs/{job_id}/translate")
    async def translate(job_id: UUID, body: Translation):
        async with lock:
            await work.reload.aio()
            job = meta(job_id)
            check_languages(body.source, body.target, job.get("asrModel"))
            current = await status(job)
            if not current["original"] or current["progress"]["stage"] not in ("Complete", "Failed", "Cancelled"):
                raise HTTPException(409, "Wait for the current operation to finish.")
            return await submit(job, body.target, body.source)

    def cue_rows(view, page):
        rows = read_json(WORK / view["id"] / "original" / f"{page}.json")
        if view["translated"]:
            for row, text in zip(rows, read_json(track(view) / f"{page}.json"), strict=True):
                row["translation"] = text
        return rows

    @api.get("/api/jobs/{job_id}/cues/{page}")
    async def cues(job_id: UUID, page: int):
        async with lock:
            await work.reload.aio()
            job = meta(job_id)
            view = inspect(job)
            if not view["original"] or not 0 <= page < view["original"]["pages"]:
                raise HTTPException(404, "Caption page is unavailable.")
            return cue_rows(view, page)

    @api.api_route("/api/jobs/{job_id}/media", methods=["GET", "HEAD"])
    async def preview(job_id: UUID, request: Request, pcm: bool = False, isolated: bool = False, download: bool = False, compact: bool = False):
        job = meta(job_id)
        if not job.get("token"):
            raise HTTPException(409, "Finish uploading to preview this file.")
        size = job["size"]
        pcm = pcm or isolated
        header = b""
        if pcm:
            root = WORK / str(job_id)
            manifest = root / "audio.json"
            async with lock:
                if not manifest.is_file() or (isolated and not isolated_ready(root, job)):
                    await work.reload.aio()
                if not manifest.is_file():
                    raise HTTPException(409, "The audio preview is still being prepared.")
                audio = read_json(manifest)
                if isolated and not isolated_ready(root, job):
                    raise HTTPException(409, "Voice isolation is still being prepared.")
            rate = audio["rate"]
            native = isolated and job.get("nativeIsolation")
            floating = native or (not isolated and audio.get("floatPCM"))
            width = 4 if floating else 2
            if isolated and not native:
                audio["samples"] = (audio["samples"] + 2) // 3
                rate = 16000
            length = audio["samples"] * width
            # A classic WAV header supports the 10-hour 48 kHz mono case.
            if length + 36 < 2**32:
                header = struct.pack("<4sI4s", b"RIFF", length + 36, b"WAVE")
                data_size = length
            else:
                header = struct.pack("<4sI4s4sIQQQI", b"RF64", 0xffffffff, b"WAVE", b"ds64",
                                     28, length + 72, length, audio["samples"], 0)
                data_size = 0xffffffff
            header += struct.pack("<4sIHHIIHH4sI", b"fmt ", 16, 3 if floating else 1, 1, rate,
                                  rate * width, width, width * 8, b"data", data_size)
            size = len(header) + length
        if compact and isolated and download:
            from urllib.parse import quote
            import lameenc
            import numpy as np

            name = quote(Path(job["name"]).stem + ".isolated.mp3", safe="")
            attachment = {"Content-Disposition": f"attachment; filename*=UTF-8''{name}"}
            if request.method == "HEAD":
                return Response(media_type="audio/mpeg", headers=attachment)

            async def mp3_chunks():
                encoder = lameenc.Encoder()
                encoder.set_in_sample_rate(rate)
                encoder.set_channels(1)
                encoder.set_bit_rate(96)
                encoder.set_quality(2)

                def encode(data):
                    if floating:
                        values = np.frombuffer(data, dtype="<f4")
                        data = np.clip(np.rint(values * 32768), -32768, 32767).astype("<i2").tobytes()
                    return bytes(encoder.encode(data))

                folder = root / ("voice48" if native else "clean")
                block_bytes = BLOCK_SECONDS * rate * width
                pos = 0
                while pos < length:
                    block, offset = divmod(pos, block_bytes)
                    count = min(2**20, block_bytes - offset, length - pos)
                    async with lock:
                        with (folder / f"{block}.pcm").open("rb") as source:
                            source.seek(offset)
                            data = source.read(count)
                    if len(data) != count:
                        raise OSError("Incomplete audio checkpoint")
                    pos += count
                    encoded = await asyncio.to_thread(encode, data)
                    if encoded:
                        yield encoded
                yield bytes(encoder.flush())

            return StreamingResponse(mp3_chunks(), media_type="audio/mpeg", headers=attachment)

        start, end = 0, size - 1
        requested = request.headers.get("range")
        headers = {"Accept-Ranges": "bytes"}
        if isolated and download:
            from urllib.parse import quote
            name = quote(Path(job["name"]).stem + ".isolated.wav", safe="")
            headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{name}"
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if not match or not any(match.groups()):
                return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
            first, last = match.groups()
            if first:
                start = int(first)
                if last:
                    end = min(end, int(last))
                elif not download:
                    end = min(end, start + PART_BYTES - 1)
            else:
                start = max(0, size - int(last))
            if end < start:
                return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        count = end - start + 1
        headers["Content-Length"] = str(count)
        mime = "audio/wav" if pcm else mimetypes.guess_type(job.get("audioName") or job["name"])[0] or ""
        if not mime.startswith(("audio/", "video/")):
            mime = "application/octet-stream"
        code = 206 if requested else 200
        if request.method == "HEAD":
            return Response(status_code=code, headers=headers, media_type=mime)

        def read_pcm(block, offset, length):
            with (root / ("voice48" if native else "clean" if isolated else "audio") / f"{block}.pcm").open("rb") as source:
                source.seek(offset)
                return source.read(length)

        async def pcm_chunks():
            if start < len(header):
                yield header[start:end + 1]
            pos = max(0, start - len(header))
            stop = end + 1 - len(header)
            block_bytes = BLOCK_SECONDS * rate * width
            while pos < stop:
                block, offset = divmod(pos, block_bytes)
                length = min(2**20, stop - pos, block_bytes - offset)
                # Modal Volume reloads require all descriptors to be closed.
                # Release the lock and file before waiting on the browser.
                async with lock:
                    data = read_pcm(block, offset, length)
                if len(data) != length:
                    raise OSError("Incomplete audio checkpoint")
                pos += length
                yield data

        def chunks():
            with UploadReader(UPLOADS / str(job_id) / "parts", size, PART_BYTES) as reader:
                reader.seek(start)
                remaining = count
                while remaining:
                    data = reader.read(min(256 * 1024, remaining))
                    remaining -= len(data)
                    yield data

        return StreamingResponse(pcm_chunks() if pcm else chunks(), status_code=code, media_type=mime, headers=headers)

    @api.get("/api/jobs/{job_id}/export/{kind}")
    async def export(job_id: UUID, kind: str, target: str | None = None, source: str = "auto"):
        from urllib.parse import quote

        async with lock:
            await work.reload.aio()
            job = meta(job_id)
            if target is not None and kind == "translated":
                check_languages(source, target, job.get("asrModel"))
                job.update(target=target, source=source)
            folder = WORK / str(job_id) / "original" if kind == "original" else track(job)
            if kind not in ("original", "translated") or not (folder / "index.json").exists():
                raise HTTPException(404, "Track is unavailable.")
            suffix = "original" if kind == "original" else job["target"]
            name = quote(f"{Path(job['name']).stem}.{suffix}.srt", safe="")
            return Response(
                (folder / "track.srt").read_bytes(),
                media_type="application/x-subrip",
                headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"},
            )

    async def stop_processing(job):
        token = job.get("token")
        if not token:
            return
        pointer = WORK / job["id"] / "runs" / f"{token}.call.json"
        calls = {job.get("call"), read_json(pointer) if pointer.exists() else None} - {None}
        if calls and cancel_call is None:
            raise HTTPException(409, "A worker is still processing this job.")
        for call in calls:
            await cancel_call(call)
        await work.reload.aio()
        if pointer.exists():
            latest = read_json(pointer)
            if latest not in calls:
                await cancel_call(latest)
                await work.reload.aio()

    @api.post("/api/jobs/{job_id}/cancel")
    async def cancel(job_id: UUID):
        async with lock:
            await work.reload.aio()
            job = meta(job_id)
            if inspect(job)["progress"]["stage"] in ("Complete", "Failed", "Uploading", "Deletion pending", "Cancelled"):
                return inspect(job)
            job["stopRequested"] = True
            await save(job)
            await stop_processing(job)
            job.pop("stopRequested", None)
            job["cancelled"] = True
            await save(job)
            return inspect(job)

    @api.delete("/api/jobs/{job_id}")
    async def delete(job_id: UUID):
        async with lock:
            await work.reload.aio()
            job = meta(job_id)
            if not job.get("deleting"):
                phase = inspect(job)["progress"]["stage"]
                if phase not in ("Uploading", "Failed", "Complete", "Cancelled"):
                    job["stopRequested"] = True
                job["deleting"] = True
                await save(job)
            if job.get("stopRequested"):
                await stop_processing(job)
                job.pop("stopRequested")
                await save(job)
            folder = WORK / str(job_id)
            if folder.exists():
                await asyncio.to_thread(shutil.rmtree, folder)
                await work.commit.aio()
            source = UPLOADS / str(job_id)
            if (source / "parts").exists():
                await asyncio.to_thread(shutil.rmtree, source / "parts")
            await asyncio.to_thread(shutil.rmtree, source)
            await flush_uploads()
            return Response(status_code=204)

    api.mount("/", StaticFiles(directory=assets, html=True), name="studio")
    return api
