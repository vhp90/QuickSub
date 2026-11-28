import io
import json
import os
from pathlib import Path
from uuid import uuid4

from .config import PART_BYTES


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    write_bytes(path, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


class UploadReader(io.RawIOBase):
    """Seek across immutable upload parts with one open file and bounded reads."""

    def __init__(self, folder, size, part_bytes=PART_BYTES):
        self.folder = Path(folder)
        self.size = size
        self.part_bytes = part_bytes
        self.pos = 0
        self.part = -1
        self.handle = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        position = {os.SEEK_SET: 0, os.SEEK_CUR: self.pos, os.SEEK_END: self.size}[whence] + offset
        if position < 0:
            raise ValueError("Negative file position")
        self.pos = position
        return position

    def readinto(self, buffer):
        count = min(len(buffer), max(0, self.size - self.pos))
        written = 0
        while written < count:
            index, offset = divmod(self.pos, self.part_bytes)
            if index != self.part:
                if self.handle:
                    self.handle.close()
                self.handle = (self.folder / f"{index:08d}.part").open("rb")
                self.part = index
            self.handle.seek(offset)
            take = min(count - written, self.part_bytes - offset)
            n = self.handle.readinto(memoryview(buffer)[written : written + take])
            if n != take:
                raise OSError("Incomplete upload part")
            self.pos += n
            written += n
        return written

    def close(self):
        if self.handle:
            self.handle.close()
        super().close()
