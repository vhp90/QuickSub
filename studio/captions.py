import re

from .config import CRISPER_SOURCES, LANGUAGES

HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
REPETITION = re.compile(
    r"\b(\w+(?:\s+\w+){0,5})(?:\s+\1){2,}\b|([\u3400-\u9fff]{1,6})\2{2,}", re.IGNORECASE
)


def route(text, target, source="auto"):
    if target not in LANGUAGES or (source != "auto" and source not in CRISPER_SOURCES):
        raise ValueError("Unsupported language")
    if source == "auto":
        source = "zh-cn" if HAN.search(text) else "en"
    if source == target:
        return []
    return [f"{source}-{target}"]


def cue_source(cue, source):
    return cue.get("speechLanguage", "auto") if source == "auto" else source


def needs_translation(cue, target, source):
    if cue.get("imported") and source == "auto":
        return True
    return bool(route(cue["text"], target, cue_source(cue, source)))


def owned_segments(timestamps, available, preferred, rate):
    """Advance past any phrase crossing the preferred cut, then resume there."""
    spans = []
    cut = min(available, preferred)
    for first, last in timestamps:
        start, end = max(0, round(first * rate)), min(available, round(last * rate))
        if start >= cut:
            break
        if end <= start:
            continue
        cut = max(cut, end)
        if spans and start < spans[-1][1]:
            raise ValueError("Voice detector returned overlapping intervals")
        # The detector normally splits around 20 s. If it fails to split,
        # respect AED's 60 s ceiling without creating a tiny trailing fragment.
        length = end - start
        pieces = (length + 60 * rate - 1) // (60 * rate)
        for i in range(pieces):
            spans.append((start + length * i // pieces, start + length * (i + 1) // pieces))
    return spans, cut


def aligned_cues(result, first_ms, last_ms):
    text = result["text"].strip()
    if not text:
        return []
    marks = []
    cursor = 0
    for word, start, end in result.get("timestamp", []):
        if not word or word in ("<blank>", "<sil>"):
            continue
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(word, cursor):
            break
        begin = max(first_ms, first_ms + round(start * 1000))
        finish = min(last_ms, first_ms + round(end * 1000))
        if finish <= begin or (marks and begin < marks[-1][2]):
            break
        marks.append((cursor, begin, finish))
        cursor += len(word)
    review = bool(REPETITION.search(text))
    if not marks or cursor != len(text):
        return [{"start": first_ms, "end": last_ms, "text": text, "review": True}]
    cues = []
    head = 0
    for i, (pos, begin, finish) in enumerate(marks):
        tail = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        long = tail - marks[head][0] >= 70 or finish - marks[head][1] >= 5500
        pause = i + 1 < len(marks) and marks[i + 1][1] - finish >= 650
        if long or pause or i + 1 == len(marks):
            body = text[marks[head][0] : tail].strip()
            cues.append({"start": marks[head][1], "end": finish, "text": body, "review": review})
            head = i + 1
    return cues


def srt_time(ms):
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def srt_entry(index, cue, text):
    return f"{index}\n{srt_time(cue['start'])} --> {srt_time(cue['end'])}\n{text}\n\n"
