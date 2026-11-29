"""QuickSub adapter for the pinned CrisperWhisper 2.0 large checkpoint."""

import math
import re

import numpy as np

from .config import CRISPER_LANGUAGES, MODELS, SPEECH_RATE

SENTENCE_END = re.compile(r"""[.!?。！？।][”’"'»）)]*\s*$""")


def load_model():
    from crisperwhisper import CrisperWhisperModel

    return CrisperWhisperModel(
        str(MODELS / "crisper"),
        backend="transformers",
        device="cuda",
        compute_type="float16",
    )


def detect_language(model, audio):
    import torch

    # The public transcribe API accepts a decoder prefix and echoes that
    # language in its result. Score Whisper's first-step language tokens
    # explicitly using the same loaded encoder and processor.
    engine = model._engine
    tokens = engine.model.generation_config.lang_to_id
    codes = [token[2:-2] for token in tokens]
    prefix = torch.tensor([[engine.sot_id]], device=engine.device)
    with torch.inference_mode():
        logits = engine.model(
            input_features=engine.extract_features(audio),
            decoder_input_ids=prefix,
            use_cache=False,
        ).logits[0, -1]
        probs = logits[list(tokens.values())].float().softmax(dim=0)
        idx = probs.argmax().item()
    code = codes[idx]
    if code not in CRISPER_LANGUAGES:
        raise ValueError(
            f"Detected {code}, which this decoder cannot select. Choose a spoken language manually."
        )
    return {"label": code, "confidence": probs[idx].item()}


def timed_cues(result, duration_ms):
    """Split the actual transcript at aligned words, retaining untimed text."""
    text = result.text.strip()
    if not text:
        return []
    anchors = []
    cursor = 0
    for word in result.words or ():
        token = word.word.strip()
        if not token or not all(
            t is not None and math.isfinite(t) for t in (word.start, word.end)
        ):
            continue
        pos = text.find(token, cursor)
        if pos == -1:
            continue
        start = max(anchors[-1][2] if anchors else 0, round(word.start * 1000))
        end = min(duration_ms, round(word.end * 1000))
        if end <= start:
            continue
        anchors.append((pos, start, end, pos + len(token)))
        cursor = pos + len(token)
    if not anchors:
        chunks = result.chunks or ()
        if chunks and " ".join(c.text for c in chunks if c.text).strip() == text:
            return [
                {
                    "start": round(c.start_sec * 1000),
                    "end": min(duration_ms, round(chunks[i + 1].start_sec * 1000))
                    if i + 1 < len(chunks)
                    else duration_ms,
                    "text": c.text,
                    "review": True,
                }
                for i, c in enumerate(chunks)
                if c.text
            ]
        return [{"start": 0, "end": duration_ms, "text": text, "review": True}]

    cues = []
    left = 0
    first_ms = anchors[0][1]
    review = bool(text[: anchors[0][0]].strip())
    for i, (_, _, end, word_end) in enumerate(anchors):
        last = i + 1 == len(anchors)
        tail = len(text) if last else anchors[i + 1][0]
        review = review or bool(text[word_end:tail].strip())
        sentence_end = tail - left >= 22 and SENTENCE_END.search(text, left, tail)
        if (
            last
            or sentence_end
            or tail - left >= 70
            or end - first_ms >= 5500
            or anchors[i + 1][1] - end >= 650
        ):
            cues.append(
                {
                    "start": first_ms,
                    "end": end,
                    "text": text[left:tail].strip(),
                    "review": review,
                }
            )
            if not last:
                left, first_ms = anchors[i + 1][:2]
                review = False
    return cues


def recognize(model, pcm, language, mode, probe):
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    observation = None
    if language == "auto":
        first, last = probe
        observation = detect_language(
            model, audio[first : min(last, first + 30 * SPEECH_RATE)]
        )
        language = observation["label"]
    options = {
        "sr": SPEECH_RATE,
        "language": language,
        "mode": mode,
        "word_timestamps": True,
        "longform_strategy": "continuation",
    }
    result = model.transcribe(audio, **options)
    duration = round(len(audio) * 1000 / SPEECH_RATE)
    cues = timed_cues(result, duration)
    if result.chunks:
        cues = recover_untimed_text(model, audio, options, cues, duration)
    for cue in cues:
        cue["speechLanguage"] = language
        cue["transcriptMode"] = mode
    return cues, observation


def recover_untimed_text(model, audio, options, cues, duration):
    """Re-listen when continuation attaches a long untimed tail to a short cue."""
    recovered = []
    for i, cue in enumerate(cues):
        left = (cues[i - 1]["end"] + cue["start"]) // 2 if i else 0
        right = (
            (cue["end"] + cues[i + 1]["start"]) // 2 if i + 1 < len(cues) else duration
        )
        if cue["review"] and len(cue["text"]) > 140 and 0 < right - left <= 30_000:
            sample = audio[left * SPEECH_RATE // 1000 : right * SPEECH_RATE // 1000]
            replacement = timed_cues(model.transcribe(sample, **options), right - left)
            if replacement and all(not row["review"] for row in replacement):
                for row in replacement:
                    row.update(
                        start=left + row["start"], end=left + row["end"], review=True
                    )
                recovered.extend(replacement)
                continue
        recovered.append(cue)
    return recovered
