import time
from functools import cached_property, lru_cache

from .captions import aligned_cues, needs_translation, owned_segments, srt_entry
from .config import BLOCK_SECONDS, CONTEXT_CUES, MODELS, PAGE_SIZE, SPEECH_RATE, UPLOADS, WORK
from .media import extract, isolation_bounds, read_samples
from .storage import UploadReader, read_json, write_bytes, write_json
from .srt import imported_cues


@lru_cache(maxsize=1)
def cpu_language_model():
    from fireredasr2s.fireredlid import FireRedLid, FireRedLidConfig

    return FireRedLid.from_pretrained(str(MODELS / "lid"), FireRedLidConfig(use_gpu=False))


def identify_speech(utterances):
    ids = [str(i) for i in range(len(utterances))]
    results = cpu_language_model().process(ids, [(SPEECH_RATE, samples) for samples in utterances])
    if [r["uttid"] for r in results] != ids or any(not r.get("lang") for r in results):
        raise RuntimeError("FireRed language identification did not finish.")
    return [{"label": r["lang"], "confidence": r["confidence"]} for r in results]


class Pipeline:
    def __init__(self, job, target, source, token, gpu, commit, handoff, *, reload_work=None, crisper_gpu=None):
        self.job = job
        self.target = target
        self.source = source
        self.root = WORK / job["id"]
        self.progress_file = self.root / "runs" / f"{token}.json"
        self.gpu = gpu
        self.crisper_gpu = crisper_gpu
        self.reload_work = reload_work
        self.commit = commit
        self.handoff = handoff
        self.deadline = time.monotonic() + 3600

    @cached_property
    def vad(self):
        from fireredasr2s.fireredvad import FireRedVad

        return FireRedVad.from_pretrained(str(MODELS / "vad" / "VAD"))

    def report(self, stage, done=0, total=0, **fields):
        write_json(self.progress_file, dict(stage=stage, done=done, total=total, **fields))
        self.commit()

    def yield_if_due(self):
        if time.monotonic() < self.deadline:
            return False
        call_id = self.handoff()
        write_json(self.progress_file.with_suffix(".call.json"), call_id)
        self.report("Queued to continue")
        return True

    def infer(self, method, *args):
        call = method.spawn(*args)
        try:
            return call.get(timeout=300)
        except TimeoutError as error:
            call.cancel()
            raise RuntimeError("Modal did not finish this inference request within five minutes. Retry to resume from saved progress.") from error

    def run(self):
        parts = UPLOADS / self.job["id"] / "parts"
        manifest_path = self.root / "audio.json"
        original = self.root / "original"
        task = self.job.get("task", "subtitles")
        if task == "translate-srt" and not (original / "index.json").exists():
            self.report("Reading subtitles")
            with UploadReader(parts, self.job["size"]) as reader:
                self.publish_original(original, imported_cues(reader))
            self.commit()
        if not (original / "index.json").exists():
            if manifest_path.exists():
                media = read_json(manifest_path)
            else:
                media = self.extract_media(parts)
            if self.job["isolate"] and not self.clean(media):
                return False
            if task == "isolate":
                self.report("Complete")
                return
            if not self.transcribe(media):
                return
            chunks = sorted((self.root / "decoded").glob("*.json"))
            pages = (cue for path in chunks for cue in read_json(path)["cues"])
            self.publish_original(original, pages)
            self.commit()
        if self.target and not self.translate(original):
            return
        self.report("Complete")

    def extract_media(self, parts):
        stage = "Decoding audio for processing"
        self.report(stage)
        rate = 48000 if self.job["isolate"] else SPEECH_RATE
        # Keep PCM decoding on the volume for long media. Coalesce UI-only
        # commits rather than forcing a storage barrier for every two minutes.
        last_report = time.monotonic()

        def progress(done, total):
            nonlocal last_report
            if time.monotonic() - last_report > 10:
                self.report(stage, done, total)
                last_report = time.monotonic()

        media = extract(parts, self.job["size"], self.root, rate, progress, self.job.get("audioOffset", 0),
                        native=self.job.get("nativeIsolation", False))
        self.commit()
        return media

    def clean(self, media):
        from .isolation import render_blocks

        full = self.job.get("nativeIsolation", False)
        speech = not full or self.job.get("task") != "isolate"
        passes = self.job.get("isolationPasses", 1)
        rate = media["rate"]
        block = rate * BLOCK_SECONDS
        quiet = set(media.get("silent_blocks", ()))
        total = media["blocks"]
        missing = [i for i in range(total) if
                   (full and not (self.root / "voice48" / f"{i}.pcm").exists()) or
                   (speech and not (self.root / "clean" / f"{i}.pcm").exists())]
        done = total - len(missing)
        for offset in range(0, len(missing), 4):
            if self.yield_if_due():
                return False
            self.report("Isolating voice", done, total)
            group = []
            for i in missing[offset:offset + 4]:
                left, right = isolation_bounds(i * block, min((i + 1) * block, media["samples"]),
                                               media["samples"], rate, passes)
                if all(j in quiet for j in range(left // block, (right - 1) // block + 1)):
                    render_blocks(self.root, media, [i], passes, full, speech, None)
                    done += 1
                else:
                    group.append(i)
            if group:
                results = self.gpu.isolate.remote_gen(self.job["id"], media, group, passes, full, speech)
                for expected, actual in zip(group, results, strict=True):
                    if actual != expected:
                        raise RuntimeError("Voice isolation returned an unexpected block")
                    done += 1
                    self.report("Isolating voice", done, total)
        self.commit()
        if missing and self.reload_work:
            self.reload_work()
        return True

    def speech_timestamps(self, pcm):
        if len(pcm) < SPEECH_RATE // 5 or not pcm.any():
            return []
        import torch

        with torch.inference_mode():
            result, _ = self.vad.detect(pcm)
        return result["timestamps"]

    def sample_languages(self, pcm, spans, folder, start, total, silent):
        rate = SPEECH_RATE
        # Inspect at most two extra storage windows. Keep each probe disjoint
        # from earlier samples, including the ASR window's boundary lookahead.
        choices = [(start + a, pcm[a:b]) for a, b in reversed(spans[-3:])]
        block = BLOCK_SECONDS * rate
        available = start + len(pcm)
        later = []
        for candidate in ((start + total - block) // 2, total - block):
            pos = max(available, candidate)
            end = min(total, pos + block)
            if pos >= end:
                continue
            available = end
            if all(i in silent for i in range(pos // block, (end - 1) // block + 1)):
                continue
            probe = read_samples(folder, rate, pos, end)
            intervals, _ = owned_segments(self.speech_timestamps(probe), len(probe), len(probe), rate)
            if intervals:
                a, b = max(intervals, key=lambda span: span[1] - span[0])
                later.append((pos + a, probe[a:b].copy()))
        samples = sorted(choices[:3 - len(later)] + later, key=lambda item: item[0])
        observations = identify_speech([samples_pcm for _, samples_pcm in samples])
        for (offset, _), observation in zip(samples, observations, strict=True):
            observation["startMs"] = round(offset * 1000 / rate)
        return observations

    def transcribe(self, media):
        rate = SPEECH_RATE
        folder = self.root / ("clean" if self.job["isolate"] else "audio")
        total = (media["samples"] * rate + media["rate"] - 1) // media["rate"]
        block = BLOCK_SECONDS * rate
        # Decoding already identified exact digital silence. The isolator can
        # affect boundaries, so this shortcut applies only to the original PCM.
        silent = set(media.get("silent_blocks", ())) if not self.job["isolate"] else set()
        start = 0
        language_path = self.root / "language.json"
        observations = read_json(language_path)["observations"] if language_path.exists() else None
        announced = False
        while start < total:
            checkpoint = self.root / "decoded" / f"{start:018d}.json"
            if checkpoint.exists():
                following = read_json(checkpoint)["next"]
                if not isinstance(following, int) or not start < following <= total:
                    raise ValueError("Invalid transcription checkpoint position")
                start = following
                continue
            if self.yield_if_due():
                return False
            if not announced:
                self.report("Detecting speech", start / rate, total / rate)
                announced = True
            if start // block in silent:
                while start < total and start // block in silent:
                    start = min(total, (start // block + 1) * block)
                write_json(checkpoint, {"next": start, "cues": []})
                self.report("Detecting speech", start / rate, total / rate)
                continue
            pcm = read_samples(folder, rate, start, min(total, start + (BLOCK_SECONDS + 24) * rate))
            timestamps = self.speech_timestamps(pcm)
            spans, consumed = owned_segments(timestamps, len(pcm), BLOCK_SECONDS * rate, rate)
            if self.job.get("asrModel") == "crisper":
                cues, observations = self.crisper_window(pcm, spans, start, total, observations, language_path)
            else:
                cues, observations = self.firered_window(
                    pcm, spans, start, total, observations, language_path, folder, silent)
            start += consumed
            write_json(checkpoint, {"next": start, "cues": cues})
            self.report("Transcribing speech", start / rate, total / rate)
        return True

    def crisper_window(self, pcm, spans, start, total, observations, language_path):
        if not spans:
            return [], observations
        rate = SPEECH_RATE
        left, right = spans[0][0], spans[-1][1]
        language = self.job["speech"]
        probe = None
        if language == "auto":
            if observations:
                language = observations[0]["label"]
            else:
                a, b = max(spans, key=lambda span: span[1] - span[0])
                probe = (a - left, b - left)
        self.report("Transcribing with CrisperWhisper", start / rate, total / rate)
        # Keep pauses and adjacent phrases together. Nyra owns the internal
        # overlapping decoder windows, QuickSub owns the resumable outer block.
        cues, detected = self.crisper_gpu.recognize.remote(
            pcm[left:right].tobytes(), language, self.job["crisperMode"], probe)
        if detected:
            observations = [{**detected, "startMs": round((start + left + probe[0]) * 1000 / rate)}]
            write_json(language_path, {"observations": observations})
        offset = round((start + left) * 1000 / rate)
        for cue in cues:
            cue["start"] += offset
            cue["end"] += offset
        return cues, observations

    def firered_window(self, pcm, spans, start, total, observations, language_path, folder, silent):
        rate = SPEECH_RATE
        cues = []
        length_order = sorted(spans, key=lambda pair: pair[1] - pair[0])
        if spans and self.job.get("speech") == "auto" and observations is None:
            self.report("Identifying spoken language", start / rate, total / rate)
            observations = self.sample_languages(pcm, length_order, folder, start, total, silent)
            write_json(language_path, {"observations": observations})
            self.commit()
        if spans and observations:
            labels = [r["label"].lower().split()[0] for r in observations]
            if (
                len(labels) >= 2
                and len(set(labels)) == 1
                and labels[0] not in ("en", "zh")
                and all(r["confidence"] >= 0.95 for r in observations)
            ):
                raise ValueError(
                    f"Speech samples identified as {labels[0]}. FireRed AED supports English and Chinese. If the detector is mistaken, select the recording language manually in a new job."
                )
        if length_order:
            results = self.infer(self.gpu.recognize, [pcm[a:b].tobytes() for a, b in length_order])
            for (a, b), result in zip(length_order, results, strict=True):
                aligned = aligned_cues(
                    result, round((start + a) * 1000 / rate), round((start + b) * 1000 / rate)
                )
                for cue in aligned:
                    cue["utteranceConfidence"] = result["confidence"]
                cues.extend(aligned)
        cues.sort(key=lambda cue: cue["start"])
        return cues, observations

    def publish_original(self, folder, cues):
        folder.mkdir(parents=True, exist_ok=True)
        page, count = [], 0
        with (folder / "track.srt").open("w", encoding="utf-8", newline="\n") as srt:
            for cue in cues:
                count += 1
                srt.write(srt_entry(count, cue, cue["text"]))
                page.append(cue)
                if len(page) == PAGE_SIZE:
                    write_json(folder / f"{(count - 1) // PAGE_SIZE}.json", page)
                    page = []
            if page:
                write_json(folder / f"{(count - 1) // PAGE_SIZE}.json", page)
        write_json(
            folder / "index.json", {"count": count, "pages": (count + PAGE_SIZE - 1) // PAGE_SIZE}
        )

    def translate(self, original):
        folder = self.root / f"tr-{self.source}-{self.target}"
        marker = folder / "index.json"
        if marker.exists() and not read_json(marker).get("untranslated"):
            return True
        folder.mkdir(parents=True, exist_ok=True)
        index = read_json(original / "index.json")
        for first in range(0, index["pages"], 8):
            if self.yield_if_due():
                return False
            pending = []
            for page in range(first, min(first + 8, index["pages"])):
                path = folder / f"{page}.json"
                saved = read_json(path) if path.exists() else None
                if saved is not None and None not in saved:
                    continue
                cues = read_json(original / f"{page}.json")
                if saved is not None:
                    for cue, text in zip(cues, saved, strict=True):
                        cue["completedTranslation"] = text
                texts = [cue["text"] for cue in cues]
                if not any(needs_translation(c, self.target, self.source) for c in cues):
                    write_json(path, texts)
                    continue
                before = read_json(original / f"{page - 1}.json")[-CONTEXT_CUES:] if page else []
                after = (read_json(original / f"{page + 1}.json")[:CONTEXT_CUES]
                         if page + 1 < index["pages"] else [])
                pending.append((page, cues, before, after))
            if pending:
                self.report("Translating captions", pending[0][0] * PAGE_SIZE, index["count"])
                results = self.gpu.translate_pages.remote_gen(pending, self.target, self.source)
                for (expected, cues, _, _), (page, texts) in zip(pending, results, strict=True):
                    if page != expected or len(texts) != len(cues) or any(
                        t is not None and (not isinstance(t, str) or not t.strip()) for t in texts
                    ):
                        raise ValueError("Translation returned an incomplete caption page")
                    write_json(folder / f"{page}.json", texts)
                    self.report("Translating captions", min((page + 1) * PAGE_SIZE, index["count"]), index["count"])
        missing = 0
        draft = folder / "track.srt.tmp"
        with draft.open("w", encoding="utf-8", newline="\n") as srt:
            for page in range(index["pages"]):
                cues = read_json(original / f"{page}.json")
                texts = read_json(folder / f"{page}.json")
                for i, (cue, text) in enumerate(zip(cues, texts, strict=True), 1):
                    if text is None:
                        missing += 1
                        text = "[Untranslated] " + cue["text"]
                    srt.write(srt_entry(page * PAGE_SIZE + i, cue, text))
        draft.replace(folder / "track.srt")
        write_json(marker, {**index, "untranslated": missing})
        self.commit()
        if missing:
            self.report("Failed", error=f"{missing} subtitle(s) still need translation. The partial SRT is available. Retry translation to process the missing lines.")
            return False
        return True
