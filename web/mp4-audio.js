import { ISOFile, MultiBufferStream } from "./assets/mp4box-2.6.0/reader.js";

const fourcc = (bytes, pos) => String.fromCharCode(...bytes.subarray(pos, pos + 4));
function header(type, size, wide = false) {
  const bytes = new Uint8Array(wide ? 16 : 8);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, wide ? 1 : size);
  bytes.set(Array.from(type, c => c.charCodeAt(0)), 4);
  if (wide) view.setBigUint64(8, BigInt(size));
  return bytes;
}
function payload(box) {
  if (!box?.data) throw new Error("Missing MP4 table");
  return new DataView(box.data.buffer, box.data.byteOffset, box.data.byteLength);
}
function startDelay(track, scale) {
  if (!track.edts?.elst) return 0;
  const edits = payload(track.edts.elst);
  const wide = edits.getUint8(0) === 1;
  if (!edits.getUint32(4)) return 0;
  const empty = wide ? edits.getBigInt64(16) === -1n : edits.getInt32(12) === -1;
  return empty ? Number(wide ? edits.getBigUint64(8) : edits.getUint32(8)) / scale : 0;
}

// Parse the movie index alone. Keep the original codec config, edit list,
// priming, sample timing and grouping. Only chunk offsets change.
export async function indexAudio(file) {
  const reader = new FileReaderSync();
  const read = (a, b) => reader.readAsArrayBuffer(file.slice(a, b));
  let brand, movie, bytes;
  for (let pos = 0, boxes = 0; pos + 8 <= file.size && boxes++ < 4096;) {
    const h = new Uint8Array(read(pos, pos + 16));
    const view = new DataView(h.buffer);
    const type = fourcc(h, 4);
    if (!pos && !["ftyp", "moov", "wide", "mdat", "free"].includes(type)) return null;
    let size = view.getUint32(0);
    if (size === 1) size = Number(view.getBigUint64(8));
    if (!size) size = file.size - pos;
    if (size < 8 || pos + size > file.size || type === "moof") return null;
    if (type === "ftyp" && size < 4096) brand = new Uint8Array(read(pos, pos + size));
    if (type === "moov") {
      if (size > 64 * 1024 * 1024) return null;
      const buffer = read(pos, pos + size);
      buffer.fileStart = 0;
      const stream = new MultiBufferStream(buffer);
      stream.initialized();
      movie = new ISOFile(stream).moov;
      bytes = new Uint8Array(buffer);
      break;
    }
    pos += size;
  }
  if (!brand || !movie?.mvhd || movie.mvex) return null;
  const kind = t => fourcc(t.mdia.hdlr.data, 8);
  const audio = movie.traks.filter(t => kind(t) === "soun");
  if (!audio.length) return null;
  const track = audio.find(t => t.tkhd.flags & 1) || audio[0];
  if (!movie.traks.some(t => kind(t) === "vide")) return null;
  const table = track.mdia.minf.stbl;
  const offsetsBox = table.stco || table.co64;
  if (!offsetsBox || table.saio || track.tref || !table.stsz || !table.stsc) return null;
  const codec = fourcc(table.stsd.data, 12);
  if (!["mp4a", "alac"].includes(codec) || payload(table.stsd).getUint32(4) !== 1) return null;
  const offsets = payload(offsetsBox), map = payload(table.stsc), sizes = payload(table.stsz);
  const width = offsetsBox.type === "stco" ? 4 : 8;
  const count = offsets.getUint32(4), runs = map.getUint32(4);
  const fixed = sizes.getUint32(4), samples = sizes.getUint32(8);
  if (!count || !runs || map.getUint32(8) !== 1 ||
      offsets.byteLength !== 8 + count * width || map.byteLength !== 8 + runs * 12 ||
      (!fixed && sizes.byteLength !== 12 + samples * 4)) return null;

  const raw = b => bytes.subarray(b.start, b.start + b.size);
  const trak = raw(track).slice();
  const patched = new DataView(trak.buffer);
  const moovSize = 8 + movie.mvhd.size + track.size;
  const prefixSize = brand.length + moovSize + 16;
  const source = new Float64Array(count);
  const logical = new Float64Array(count + 1);
  let end = prefixSize, run = 0, sample = 0;
  for (let i = 0; i < count; i++) {
    if (run + 1 < runs && i + 1 === map.getUint32(8 + 12 * (run + 1))) run++;
    const n = map.getUint32(12 + 12 * run);
    if (!n || sample + n > samples) return null;
    let length = n * fixed;
    if (!fixed) for (let j = sample; j < sample + n; j++) length += sizes.getUint32(12 + 4 * j);
    sample += n;
    const p = 8 + width * i;
    source[i] = width === 4 ? offsets.getUint32(p) : Number(offsets.getBigUint64(p));
    if (!Number.isSafeInteger(source[i]) || source[i] + length > file.size) return null;
    const at = offsetsBox.start - track.start + offsetsBox.hdr_size + p;
    if (width === 4) {
      if (end > 0xffffffff) return null;
      patched.setUint32(at, end);
    } else patched.setBigUint64(at, BigInt(end));
    logical[i] = end;
    end += length;
  }
  if (sample !== samples) return null;
  logical[count] = end;
  const prefix = new Uint8Array(prefixSize);
  let pos = 0;
  for (const part of [brand, header("moov", moovSize), raw(movie.mvhd), trak,
    header("mdat", end - prefixSize + 16, true)]) {
    prefix.set(part, pos); pos += part.length;
  }
  const start = startDelay(track, movie.mvhd.timescale);
  const origin = Math.min(...movie.traks.filter(t => ["vide","soun"].includes(kind(t)))
    .map(t => startDelay(t, movie.mvhd.timescale)));
  return {
    size: end, offset: Math.max(0, start - origin),
    // Merge nearby disk reads. Thousands of tiny interleaved chunks otherwise
    // become thousands of filesystem operations per upload part on phones.
    slice(start, stop) {
      const out = new Uint8Array(stop - start);
      let dest = 0;
      if (start < prefixSize) {
        const head = prefix.subarray(start, stop);
        out.set(head);
        dest = head.length;
      }
      let lo = 0, hi = count;
      while (lo < hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (logical[mid + 1] <= start) lo = mid + 1; else hi = mid;
      }
      let ranges = [], first = 0, last = 0;
      function flush() {
        if (!ranges.length) return;
        const window = new Uint8Array(read(first, last));
        for (const [a, b] of ranges) {
          out.set(window.subarray(a - first, b - first), dest);
          dest += b - a;
        }
        ranges = [];
      }
      for (let i = lo; i < count && logical[i] < stop; i++) {
        const a = source[i] + Math.max(0, start - logical[i]);
        const b = source[i] + Math.min(stop, logical[i + 1]) - logical[i];
        if (a === b) continue;
        if (ranges.length && (a < last || a - last > 64 * 1024 || b - first > 2 * 1024 * 1024)) flush();
        if (!ranges.length) first = a;
        ranges.push([a, b]);
        last = b;
      }
      flush();
      if (dest !== out.length) throw new Error("Incomplete indexed audio part.");
      return out.buffer;
    }
  };
}
