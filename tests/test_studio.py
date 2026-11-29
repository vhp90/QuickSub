import hashlib
import io
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi.testclient import TestClient

from studio import api, pipeline
from studio.captions import aligned_cues, owned_segments, route, srt_entry
from studio.config import LANGUAGES, SPEECH_RATE
from studio.media import UploadReader, extract, isolation_bounds
from studio.models import Models
from studio.pipeline import Pipeline
from studio.storage import read_json, write_json


class Captions(unittest.TestCase):
    def test_context_is_distinct_from_current_line(self):
        import json

        model = Models()
        cues = [
            {"text": text, "start": i * 1000, "end": (i + 1) * 1000}
            for i, text in enumerate(("昨天", "回家", "okay"))
        ]
        with patch.object(model, "translate_batch", return_value=["yesterday", "go home"]) as decode:
            self.assertEqual(
                model.translate_captions(cues, "en", "auto"), ["yesterday", "go home", "okay"]
            )
            message = decode.call_args.args[0][1][0]["content"]
            self.assertTrue(message.endswith("【原句】回家"))
            self.assertIn(
                json.dumps([["昨天"], ["okay"]], ensure_ascii=False), message
            )

    def test_context_across_pages_stops_at_silence(self):
        model = Models()
        cue = {"text": "回家", "start": 20000, "end": 21000}
        previous = [{"text": "yesterday", "start": 18500, "end": 19500}]
        following = [{"text": "unrelated", "start": 40500, "end": 41000}]
        with patch.object(model, "translate_batch", return_value=["go home"]) as decode:
            self.assertEqual(model.translate_captions([cue], "en", "auto", previous, following), ["go home"])
            message = decode.call_args.args[0][0][0]["content"]
            self.assertIn("yesterday", message)
            self.assertNotIn("unrelated", message)

    def test_repetition_count(self):
        model = Models()
        with patch.object(model, "translate_batch", return_value=["No way."]):
            actual = model.translate_captions(
                [{"text": "没办法" * 12, "start": 0, "end": 3000}], "en", "auto"
            )
            self.assertEqual(actual[0].count("No way."), 12)

    def test_bad_decode_is_local_and_stutter_retry_preserves_source(self):
        model = Models()
        cues = [{"text": t, "start": i, "end": i + 1} for i, t in
                enumerate(("我我我想走", "明白", "走吧", "你好"))]
        cues[-1]["completedTranslation"] = "Hi."
        with patch.object(model, "translate_batch", side_effect=[
            ["", "Got\nit.", ""], ["I want to leave."], [""]
        ]) as decode:
            self.assertEqual(model.translate_captions(cues, "en", "auto"),
                             ["I want to leave.", "Got it.", None, "Hi."])
            self.assertTrue(decode.call_args_list[1].args[0][0][0]["content"].endswith("我想走"))
            self.assertEqual(cues[0]["text"], "我我我想走")

    def test_outer_blocks_keep_native_isolation_window_positions(self):
        rate = 48000
        for start, end in [(0, 120), (120, 240), (240, 301)]:
            left, right = isolation_bounds(start * rate, end * rate, 301 * rate, rate)
            self.assertEqual(left % (6 * rate), 0)
            self.assertEqual(right, min(301 * rate, (end + 8) * rate))
            self.assertLessEqual(left, max(0, (start - 2) * rate))

    def test_repeated_pass_context_covers_every_contributing_window(self):
        # Enumerate which samples can influence each stored block. The final
        # native window ends at EOF, even when it falls off the six-second grid.
        for total in (241, 246, 247, 251, 257):
            windows = [*range(0, total - 8, 6), total - 8]
            for start in range(0, total, 120):
                end = min(total, start + 120)
                first, last = start, end
                for passes in (1, 2, 3):
                    relevant = [w for w in windows if w < last and w + 8 > first]
                    first, last = min(relevant), max(relevant) + 8
                    left, right = isolation_bounds(start, end, total, 1, passes)
                    self.assertLessEqual(left, first)
                    self.assertGreaterEqual(right, last)

    def test_wording_and_long_timecode(self):
        text = "fuck fuck fuck"
        (row,) = aligned_cues(
            {"text": text, "timestamp": [(w, i, i + 0.5) for i, w in enumerate(text.split())]},
            36000000,
            36003000,
        )
        self.assertEqual(row["text"], text)
        self.assertTrue(row["review"])
        self.assertIn("10:00:00,000 --> 10:00:02,500", srt_entry(1, row, text))

    def test_boundary_ownership_and_translation(self):
        spans, cut = owned_segments([(116, 126), (127, 130)], 144000, 120000, 1000)
        self.assertEqual((spans, cut), ([(116000, 126000)], 126000))
        self.assertEqual(route("你好", "de"), ["zh-cn-de"])
        self.assertEqual(route("hello", "en"), [])
        self.assertEqual(route("你好", "en"), ["zh-cn-en"])
        self.assertEqual(len(LANGUAGES), 37)

    def test_alignment_fallback_preserves_every_character(self):
        result = {"text": "你好 damn", "timestamp": [("incomplete", 0, 1)]}
        self.assertEqual(
            aligned_cues(result, 2, 900),
            [{"start": 2, "end": 900, "text": "你好 damn", "review": True}],
        )

    def test_extract_seekable_multipart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            signal = (np.sin(np.arange(32000) * 0.033) * 4096).astype("<i2")
            data = io.BytesIO()
            with wave.open(data, "wb") as output:
                output.setparams((1, 2, 32000, 0, "NONE", ""))
                output.writeframes(signal.tobytes())
            body = data.getvalue()
            for i in range(0, len(body), 1000):
                (root / f"{i // 1000:08d}.part").write_bytes(body[i : i + 1000])
            with UploadReader(root, len(body), 1000) as reader:
                reader.seek(-2033, 2)
                self.assertEqual(reader.read(), body[-2033:])
            with patch("studio.media.UploadReader", lambda parts, n: UploadReader(parts, n, 1000)):
                manifest = extract(root, len(body), root, SPEECH_RATE, lambda *_: None)
            self.assertEqual(manifest["samples"], 16000)
            self.assertEqual((root / "audio/0.pcm").stat().st_size, 32000)


class FakeGPU:
    def __init__(self):
        self.calls = []
        self.recognize = SimpleNamespace(spawn=lambda *args: SimpleNamespace(get=lambda timeout: self.decode(*args)))
        self.translate_pages = SimpleNamespace(remote_gen=lambda pages, target, source: (
            (page, self.translate_text(cues, target, source, before, after))
            for page, cues, before, after in pages
        ))
        self.fail_translation = True

    def decode(self, utterances):
        self.calls.extend(map(len, utterances))
        return [
            {"text": "damn", "confidence": 0.8, "timestamp": [("damn", 0, len(u) / 32000)]}
            for u in utterances
        ]

    def translate_text(self, texts, target, source, before=(), after=()):
        if self.fail_translation:
            raise ValueError("translation interrupted")
        return ["übersetzt" for t in texts]


class Detector:
    def detect(self, pcm):
        mask = np.r_[False, pcm != 0, False].astype(int)
        edges = np.flatnonzero(np.diff(mask)).reshape(-1, 2)
        return {"timestamps": edges / SPEECH_RATE}, None


class PipelineTest(unittest.TestCase):
    def test_language_probe_uses_later_speech_and_skips_silent_blocks(self):
        run = Pipeline({"id": "language"}, None, "auto", "attempt", None, lambda: None, None)
        run.vad = Detector()
        rate = SPEECH_RATE
        head = np.ones(rate * 4, dtype="<i2")
        with patch.object(pipeline, "read_samples", side_effect=lambda folder, r, a, b:
                          np.ones(b - a, dtype="<i2")) as read, patch.object(
                              pipeline, "identify_speech", side_effect=lambda samples:
                              [{"label": "en", "confidence": 0.99} for _ in samples]):
            rows = run.sample_languages(head, [(0, len(head))], None, 0, 600 * rate, {2})
            self.assertEqual([r["startMs"] for r in rows], [0, 480000])
            read.assert_called_once()

    def test_imported_srt_timing_text_and_encoding(self):
        from studio.srt import imported_cues

        body = "1\r\n10:02:03,004 --> 10:02:05,987\r\nFirst line\r\nSecond line"
        for encoding in ("utf-8-sig", "utf-16"):
            rows = list(imported_cues(io.BytesIO(body.encode(encoding))))
            self.assertEqual(rows, [dict(start=36123004, end=36125987,
                                         text="First line\nSecond line", imported=True)])
        with self.assertRaisesRegex(ValueError, "cue 1"):
            list(imported_cues(io.BytesIO(b"1\ninvalid timing\nspeech")))

    def test_partial_export_and_selective_retry(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "WORK", Path(tmp)):
            gpu = FakeGPU()
            run = Pipeline({"id": "partial"}, "de", "auto", "attempt", gpu, lambda: None, lambda: "next")
            rows = [{"text": t, "start": i * 1000, "end": i * 1000 + 500}
                    for i, t in enumerate(["hello", "goodbye"])]
            original = run.root / "original"
            run.publish_original(original, rows)
            folder = run.root / "tr-auto-de"
            with patch.object(gpu, "translate_text", return_value=["Hallo", None]):
                self.assertFalse(run.translate(original))
            self.assertEqual(read_json(folder / "index.json")["untranslated"], 1)
            self.assertIn("[Untranslated] goodbye", (folder / "track.srt").read_text())
            with patch.object(gpu, "translate_text", return_value=["Hallo", "Tschüss"]) as decode:
                self.assertTrue(run.translate(original))
                self.assertEqual([c["completedTranslation"] for c in decode.call_args.args[0]], ["Hallo", None])
            self.assertEqual(read_json(folder / "index.json")["untranslated"], 0)
            self.assertEqual((folder / "track.srt").read_text(encoding="utf-8"),
                             srt_entry(1, rows[0], "Hallo") + srt_entry(2, rows[1], "Tschüss"))
    def test_silence_gap_boundary_and_resume(self):
        # Five minutes include a mostly silent middle window and speech across a block seam.
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "WORK", Path(tmp)):
            job = {"id": "test", "size": 1, "isolate": False}
            gpu = FakeGPU()
            run = Pipeline(job, "de", "auto", "attempt", gpu, lambda: None, lambda: "next")
            root = run.root
            (root / "audio").mkdir(parents=True)
            total = 300 * SPEECH_RATE
            pcm = np.zeros(total, dtype="<i2")
            for a, b in [(1, 2), (119, 122), (298, 299)]:
                pcm[a * SPEECH_RATE : b * SPEECH_RATE] = 42
            step = 120 * SPEECH_RATE
            for i, start in enumerate(range(0, total, step)):
                (root / "audio" / f"{i}.pcm").write_bytes(pcm[start : start + step].tobytes())
            write_json(root / "audio.json", {"rate": SPEECH_RATE, "samples": total, "blocks": 3})
            run.vad = Detector()
            with self.assertRaisesRegex(ValueError, "translation interrupted"):
                run.run()
            rows = read_json(root / "original/0.json")
            self.assertEqual(
                [(c["start"], c["end"]) for c in rows],
                [(1000, 2000), (119000, 122000), (298000, 299000)],
            )
            self.assertEqual(gpu.calls, [32000, 96000, 32000])
            gpu.fail_translation = False
            run.run()
            self.assertEqual(len(gpu.calls), 3)
            self.assertEqual(read_json(root / "tr-auto-de/0.json"), ["übersetzt"] * 3)

    def test_isolation_context_trim_and_silent_gpu_bypass(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "WORK", Path(tmp)):
            gpu = FakeGPU()
            run = Pipeline(
                {"id": "test", "size": 1, "isolate": True, "nativeIsolation": True, "task": "isolate", "isolationPasses": 2},
                None,
                "auto",
                "run",
                gpu,
                lambda: None,
                lambda: "next",
            )
            folder = run.root / "audio"
            folder.mkdir(parents=True)
            size = 48000 * 120
            first = np.zeros(size, dtype="<i2")
            first[-24:] = np.arange(24)
            last = np.arange(47999, dtype="<i2")
            (folder / "0.pcm").write_bytes(first.tobytes())
            (folder / "1.pcm").write_bytes(last.tobytes())
            from studio.isolation import render_blocks, render_groups
            def isolate(job_id, media, indices, passes, native, speech):
                for group in render_groups(indices, passes, set()):
                    render_blocks(run.root, media, group, passes, native, speech,
                                 SimpleNamespace(isolate=lambda samples, rate: samples))
                    yield from group
            gpu.isolate = SimpleNamespace(remote_gen=isolate)
            self.assertTrue(run.clean({"samples": size + len(last), "rate": 48000, "blocks": 2}))
            data = b"".join((run.root / "voice48" / f"{i}.pcm").read_bytes() for i in (0, 1))
            self.assertEqual(data, (np.r_[first, last].astype("<f4") / 32768).tobytes())
            # A ten-hour timeline must never submit digital silence to a GPU.
            job = {"id": "silent", "size": 1, "isolate": False}
            run = Pipeline(job, None, "auto", "run", None, lambda: None, lambda: "next")
            minutes = 600
            write_json(
                run.root / "audio.json", {"samples": minutes * 60 * 16000, "rate": 16000, "blocks": 300,
                                           "silent_blocks": list(range(300))}
            )

            with patch.object(pipeline, "read_samples", side_effect=AssertionError("unexpected PCM read")):
                run.run()
            self.assertEqual(len(list((run.root / "decoded").glob("*.json"))), 1)
            self.assertEqual(read_json(run.root / "original/index.json")["count"], 0)
            self.assertEqual((run.root / "original/track.srt").read_bytes(), b"")


class Lifecycle(unittest.TestCase):
    def test_cancel_and_delete_recover_after_interrupted_stop(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", STUDIO_PASSWORD="test"):
            root = Path(tmp)
            vol = SimpleNamespace(commit=SimpleNamespace(aio=AsyncMock()), reload=SimpleNamespace(aio=AsyncMock()))
            stop = AsyncMock()
            with patch.object(api, "UPLOADS", root / "uploads"), patch.object(api, "WORK", root / "work"):
                app = api.make_app(vol, vol, AsyncMock(), AsyncMock(return_value="Worker ended."),
                                   Path(__file__).parents[1] / "web", cancel_call=stop)
                with TestClient(app, base_url="https://testserver") as client:
                    client.headers["x-quicksub"] = "studio"
                    client.post("/api/session", json={"password": "test"}).raise_for_status()
                    for action in ("cancel", "delete"):
                        job = client.post("/api/jobs", json={"size": 1, "name": "x.wav"}).json()
                        metadata = api.UPLOADS / job["id"] / "job.json"
                        job = read_json(metadata)
                        job.update(call="fc-example", token="active")
                        write_json(metadata, job)
                        path = "/api/jobs/" + job["id"]
                        self.assertEqual(client.get("/api/jobs").json()[0]["progress"]["stage"], "Failed")
                        invoke = (lambda: client.post(path + "/cancel")) if action == "cancel" else (lambda: client.delete(path))
                        stop.side_effect = [api.HTTPException(503, "temporarily unavailable"), None]
                        self.assertEqual(invoke().status_code, 503)
                        self.assertTrue(read_json(metadata)["stopRequested"])
                        self.assertEqual(invoke().status_code, 200 if action == "cancel" else 204)
                        if action == "cancel":
                            self.assertEqual(client.get(path).json()["progress"]["stage"], "Cancelled")
                            self.assertEqual(client.delete(path).status_code, 204)
                        self.assertEqual(client.get(path).status_code, 404)

    def test_upload_retry_submission_and_independent_exports(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict("os.environ", STUDIO_PASSWORD="demo-test-only"),
        ):
            root = Path(temp)
            volume = SimpleNamespace(
                commit=SimpleNamespace(aio=AsyncMock()), reload=SimpleNamespace(aio=AsyncMock())
            )
            spawn = AsyncMock(return_value=SimpleNamespace(object_id="fc-test"))
            with (
                patch.object(api, "UPLOADS", root / "uploads"),
                patch.object(api, "WORK", root / "work"),
                patch.object(api, "PART_BYTES", 3),
            ):
                app = api.make_app(
                    volume,
                    volume,
                    spawn,
                    AsyncMock(return_value=None),
                    Path(__file__).parents[1] / "web",
                )
                with TestClient(app, base_url="https://testserver") as client:
                    self.assertEqual(client.get("/api/jobs").status_code, 401)
                    client.headers["x-quicksub"] = "studio"
                    self.assertEqual(
                        client.post("/api/session", json={"password": "wrong"}).status_code, 401
                    )
                    login = client.post("/api/session", json={"password": "demo-test-only"})
                    cookie = login.headers["set-cookie"]
                    for flag in ("HttpOnly", "Secure", "Max-Age=31536000"):
                        self.assertIn(flag, cookie)
                    self.assertEqual(client.get("/history").status_code, 200)
                    self.assertEqual(
                        client.post(
                            "/api/jobs", json={"size": 5, "name": "x", "speech": "de"}
                        ).status_code,
                        422,
                    )
                    base = {"size": 5, "name": "test.mov"}
                    for settings in ({"asrModel": "unknown"}, {"crisperMode": "verbatim"},
                                     {"asrModel": "crisper", "speech": "mixed"},
                                     {"asrModel": "crisper", "task": "isolate"}):
                        self.assertEqual(client.post("/api/jobs", json=base | settings).status_code, 422)
                    cw = client.post("/api/jobs", json=base | {"asrModel": "crisper", "speech": "hi",
                                                              "source": "hi", "target": "en"}).json()
                    self.assertEqual((cw["speech"], cw["crisperMode"]), ("hi", "intended"))
                    cw_path = "/api/jobs/" + cw["id"]
                    cw_track = root / "work" / cw["id"] / "tr-hi-en"
                    write_json(cw_track / "index.json", {"count": 1, "pages": 1})
                    (cw_track / "track.srt").write_text("Hindi to English")
                    detail = client.get(cw_path).json()
                    self.assertEqual(detail["asrModel"], "crisper")
                    self.assertEqual(detail["tracks"], [{"source": "hi", "target": "en"}])
                    self.assertEqual(client.get(cw_path + "/export/translated?source=hi&target=en").text,
                                     "Hindi to English")
                    job = client.post("/api/jobs", json=base).json()
                    self.assertEqual(job["asrModel"], "firered")
                    path = "/api/jobs/" + job["id"]
                    self.assertEqual(client.post(path + "/start").status_code, 409)
                    for i, body in [(0, b"abc"), (0, b"abc"), (1, b"de")]:
                        res = client.put(
                            f"{path}/parts/{i}",
                            content=body,
                            headers={"x-content-sha256": hashlib.sha256(body).hexdigest()},
                        )
                        self.assertEqual(res.status_code, 200, res.text)
                    self.assertEqual(len(client.get(path + "/parts").json()), 2)
                    self.assertEqual(client.post(path + "/start").json()["progress"]["stage"], "Queued")
                    media = client.get(path + "/media", headers={"Range": "bytes=2-4"})
                    self.assertEqual((media.status_code, media.content), (206, b"cde"))
                    self.assertEqual(
                        client.get(path + "/media", headers={"Range": "bytes=8-"}).status_code, 416
                    )
                    client.post(path + "/start")
                    spawn.assert_awaited_once()
                    original = root / "work" / job["id"] / "original"
                    write_json(original / "index.json", {"count": 1, "pages": 1})
                    token = client.get(path).json()["token"]
                    write_json(original.parent / "runs" / f"{token}.json", {"stage": "Complete"})
                    write_json(original.parent / "audio.json", {"samples": 3, "rate": 16000})
                    pcm = original.parent / "audio" / "0.pcm"
                    pcm.parent.mkdir()
                    pcm.write_bytes(bytes(range(6)))
                    self.assertEqual(client.get(path).json()["audioPreview"], "media?pcm=true")
                    preview = client.get(path + "/media?pcm=true", headers={"Range": "bytes=42-46"})
                    self.assertEqual((preview.status_code, preview.content), (206, bytes([0, 0, 0, 1, 2])))
                    cue = {"start": 500, "end": 820, "text": "damn", "review": False}
                    write_json(original / "0.json", [cue])
                    (original / "track.srt").write_text(srt_entry(1, cue, "damn"))
                    self.assertEqual(client.get(path + "/cues/0").json(), [cue])
                    self.assertEqual(client.get(path + "?firstPage=true").json()["firstCues"], [cue])
                    self.assertNotIn("firstCues", client.get(path).json())
                    summary = client.get("/api/jobs?sidebar=true").json()[0]
                    self.assertEqual(set(summary), {"id", "name", "created", "progress"})
                    self.assertIn("damn", client.get(path + "/export/original").text)
                    self.assertEqual(
                        client.post(path + "/translate", json={"target": "de"}).status_code, 200
                    )
                    self.assertEqual(client.get(path + "/export/translated").status_code, 404)
                    self.assertEqual(client.get(path + "/export/original").status_code, 200)
                    archived = original.parent / "tr-auto-fr"
                    write_json(archived / "index.json", {"count": 1, "pages": 1})
                    (archived / "track.srt").write_text("archived translation")
                    self.assertEqual(
                        client.get(path + "/export/translated?source=auto&target=fr").text,
                        "archived translation",
                    )
                    self.assertEqual(
                        client.get("/api/jobs").json()[0]["tracks"], [{"source": "auto", "target": "fr"}]
                    )
