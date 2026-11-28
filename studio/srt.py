import io
import re


def imported_cues(reader):
    bom = reader.read(3)
    reader.seek(0)
    encoding = "utf-16" if bom.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    timestamp = r"(\d+):([0-5]\d):([0-5]\d)[,.](\d{3})"
    timing = re.compile(timestamp + r"\s*-->\s*" + timestamp + r"(?:\s+.*)?")

    def millis(groups):
        hours, minutes, seconds, ms = map(int, groups)
        return ((hours * 60 + minutes) * 60 + seconds) * 1000 + ms

    def parse(lines, number):
        if lines[0].strip().isdigit():
            lines = lines[1:]
        match = timing.fullmatch(lines[0].strip()) if lines else None
        if not match or len(lines) < 2:
            raise ValueError(f"Invalid timing or missing text in SRT cue {number}.")
        start, end = millis(match.groups()[:4]), millis(match.groups()[4:])
        if end <= start:
            raise ValueError(f"SRT cue {number} ends before or at its start.")
        return dict(start=start, end=end, text="\n".join(lines[1:]), imported=True)

    lines, count = [], 0
    with io.TextIOWrapper(io.BufferedReader(reader), encoding=encoding) as stream:
        for line in stream:
            if line.strip():
                lines.append(line.rstrip("\n"))
            elif lines:
                count += 1
                yield parse(lines, count)
                lines = []
        if lines:
            yield parse(lines, count + 1)
        elif not count:
            raise ValueError("The SRT file contains no subtitles.")
