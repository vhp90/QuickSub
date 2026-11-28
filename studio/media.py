import numpy as np

from .config import BLOCK_SECONDS, ISOLATION_OVERLAP_SECONDS, ISOLATION_WINDOW_SECONDS
from .storage import UploadReader, write_bytes, write_json


class PCMWriter:
    def __init__(self, folder, rate, dtype="<i2"):
        self.dtype = np.dtype(dtype)
        self.folder = folder
        self.capacity = rate * BLOCK_SECONDS * self.dtype.itemsize
        self.buffer = bytearray()
        self.silent_blocks = []
        self.count = self.samples = 0

    def put(self, data):
        view = memoryview(data).cast("B")
        while view:
            take = min(self.capacity - len(self.buffer), len(view))
            self.buffer.extend(view[:take])
            self.samples += take // self.dtype.itemsize
            view = view[take:]
            if len(self.buffer) == self.capacity:
                self.flush()

    def flush(self):
        if self.buffer:
            if not np.frombuffer(self.buffer, dtype=self.dtype).any():
                self.silent_blocks.append(self.count)
            write_bytes(self.folder / f"{self.count}.pcm", self.buffer)
            self.count += 1
            self.buffer.clear()


def extract(parts, size, folder, rate, progress, offset=0, native=False):
    import av

    writer = PCMWriter(folder / "audio", rate, "<f4" if native else "<i2")
    width = writer.dtype.itemsize
    # Nested playlists and external media references are outside the upload.
    formats = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,ogg,wav,mp3,flac,aac,mpeg,mpegts,asf,aiff,ac3,eac3,amr,caf,flv"
    options = {"format_whitelist": formats, "protocol_whitelist": "pipe"}
    silence = bytes(rate * width)
    with UploadReader(parts, size) as reader, av.open(reader, options=options) as container:
        if not container.streams.audio:
            raise ValueError("This file has no audio track.")
        stream = next(
            (s for s in container.streams.audio if s.disposition & av.stream.Disposition.default),
            container.streams.audio[0],
        )
        origin = (container.start_time or 0) / av.time_base - offset
        converter = av.AudioResampler(format="fltp" if native else "s16",
                                      layout=stream.codec_context.layout if native else "mono", rate=rate)
        duration = (container.duration or 0) / av.time_base

        def accept(frame):
            start = (
                writer.samples
                if frame.pts is None
                else round((float(frame.pts * frame.time_base) - origin) * rate)
            )
            # Timestamp rounding in millisecond timebases can jitter by one tick.
            if abs(start - writer.samples) <= rate // 1000:
                start = writer.samples
            while writer.samples < start:
                writer.put(silence[: width * min(rate, start - writer.samples)])
            skip = max(0, writer.samples - start)
            channels = frame.to_ndarray()
            pcm = channels.mean(axis=0) if native else channels.reshape(-1)
            writer.put(pcm[skip:].astype(writer.dtype, copy=False))

        for frame in container.decode(stream):
            before = writer.count
            for output in converter.resample(frame):
                accept(output)
            if writer.count != before:
                progress(writer.samples / rate, duration)
        for output in converter.resample(None):
            accept(output)
    writer.flush()
    if not writer.samples:
        raise ValueError("The audio track contains no decodable samples.")
    manifest = {
        "samples": writer.samples,
        "rate": rate,
        "blocks": writer.count,
        "silent_blocks": writer.silent_blocks,
        "floatPCM": native,
    }
    write_json(folder / "audio.json", manifest)
    return manifest


def isolation_bounds(start, end, total, rate, passes=1):
    window = ISOLATION_WINDOW_SECONDS * rate
    hop = window - ISOLATION_OVERLAP_SECONDS * rate
    # Include the preceding overlapping window. Anchor its start to the
    # recording, so storage blocks cannot shift the model's window grid.
    extra = (passes - 1) * ((window + hop - 1) // hop) * hop
    left = max(0, (start // hop - 1) * hop - extra)
    right = min(total, ((end + hop - 1) // hop) * hop + window + extra)
    if right == total:
        # The SDK anchors its final full window to EOF. A short last storage
        # block can otherwise start too late to reproduce that window.
        left = min(left, max(0, ((total - window) // hop) * hop - extra))
    return left, right


def read_samples(folder, rate, start, end, dtype="<i2"):
    """Read a bounded sample range, even when it straddles two disk blocks."""
    width = np.dtype(dtype).itemsize
    chunks = []
    block = rate * BLOCK_SECONDS
    while start < end:
        index, offset = divmod(start, block)
        take = min(end - start, block - offset)
        with (folder / f"{index}.pcm").open("rb") as source:
            source.seek(offset * width)
            data = source.read(take * width)
        if len(data) != take * width:
            raise OSError("Audio checkpoint is incomplete")
        chunks.append(data)
        start += take
    return np.frombuffer(b"".join(chunks), dtype=dtype)
