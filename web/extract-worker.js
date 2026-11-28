// Identify standalone audio before loading either demuxer. MP3 may start
// with an ID3 tag; a file slice skips it without reading it into memory.
function standaloneAudio(file) {
  const read = (start, size) => new Uint8Array(new FileReaderSync().readAsArrayBuffer(file.slice(start, start + size)));
  const head = read(0, 12);
  const magic = String.fromCharCode(...head.subarray(0, 4));
  if (magic === "fLaC" && /\.flac$/i.test(file.name)) return true;
  if (["RIFF", "RF64", "RIFX"].includes(magic) && String.fromCharCode(...head.subarray(8)) === "WAVE") return true;
  if (!/\.mp3$/i.test(file.name)) return false;
  let offset = 0;
  if (magic.startsWith("ID3")) {
    if (head.length < 10 || head.subarray(6, 10).some(b => b >= 128)) return false;
    offset = 10 + head.subarray(6, 10).reduce((size, byte) => size * 128 + byte, 0);
    if (head[3] === 4 && (head[5] & 16)) offset += 10;
  }
  const frame = read(offset, 2048);
  if (frame.length < 4 || frame[0] !== 255 || (frame[1] & 0xe6) !== 0xe2) return false;
  const version = (frame[1] >> 3) & 3, bitrate = frame[2] >> 4, sample = (frame[2] >> 2) & 3;
  if (version === 1 || bitrate === 0 || bitrate === 15 || sample === 3) return false;
  const rates = version === 3 ? [0,32,40,48,56,64,80,96,112,128,160,192,224,256,320] :
    [0,8,16,24,32,40,48,56,64,80,96,112,128,144,160];
  const hz = [44100,48000,32000][sample] / (version === 3 ? 1 : version === 2 ? 2 : 4);
  const next = Math.floor((version === 3 ? 144000 : 72000) * rates[bitrate] / hz) + ((frame[2] >> 1) & 1);
  return frame[next] === 255 && (frame[next + 1] & 0xfe) === (frame[1] & 0xfe);
}

// WORKERFS reads slices of the selected File. Random-access output goes to
// origin-private storage so neither the video nor the extracted track fills RAM.
async function extract(file, voice = null) {
  const { default: createCore } = await import("./assets/ffmpeg-0.12.10/ffmpeg-core.js");
  const core = await createCore();
  const fs = core.FS;
  fs.mkdir("/in");
  const blobs = [{ name: "media", data: file }];
  if (voice) blobs.push({name: "voice.wav", data: voice});
  fs.mount(fs.filesystems.WORKERFS, { blobs }, "/in");
  // FFmpeg asks for small adjacent ranges. Coalesce them into a single
  // device read, especially for unindexed formats such as transport streams.
  const node = fs.lookupPath("/in/media").node;
  const reader = new FileReaderSync();
  let cache = new Uint8Array(), base = 0;
  node.stream_ops = { ...node.stream_ops, read(stream, buffer, offset, length, position) {
    const count = Math.min(length, Math.max(0, file.size - position));
    let done = 0;
    while (done < count) {
      const pos = position + done;
      if (pos < base || pos >= base + cache.length) {
        base = pos;
        cache = new Uint8Array(reader.readAsArrayBuffer(file.slice(pos, pos + Math.max(count - done, 1024 * 1024))));
        if (!cache.length) throw new Error("The selected file became unreadable. Select it again.");
      }
      const n = Math.min(count - done, base + cache.length - pos);
      buffer.set(cache.subarray(pos - base, pos - base + n), offset + done);
      done += n;
    }
    return count;
  }};
  let errors = [];
  core.setLogger(({ type, message }) => {
    if (type === "stderr") errors = [...errors.slice(-3), message];
  });
  const input = ["-protocol_whitelist", "file", "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,ogg,wav,mp3,flac,aac,mpeg,mpegts,asf,aiff,ac3,eac3,amr,caf,flv", "-i", "/in/media"];
  core.ffprobe("-v", "error", ...input, "-show_entries",
    "format=start_time:stream=index,codec_type,codec_name,start_time:stream_disposition=default,attached_pic",
    "-of", "json", "-o", "/probe.json");
  if (!fs.analyzePath("/probe.json").exists)
    throw new Error("This file could not be read on this device. " + errors.join(" "));
  const info = JSON.parse(fs.readFile("/probe.json", { encoding: "utf8" }));
  if (!Array.isArray(info.streams)) throw new Error("Unsupported or damaged media file.");
  const tracks = info.streams.filter(s => s.codec_type === "audio");
  const audio = tracks.find(s => s.disposition?.default) || tracks[0];
  if (!audio) throw new Error("This file has no audio track.");
  const video = info.streams.find(s => s.codec_type === "video" && !s.disposition?.attached_pic);
  if (voice && !video) throw new Error("The selected file has no video track.");
  if (!voice && !info.streams.some(s => s.codec_type === "video"))
    return { file, audioName: file.name, offset: 0 };

  const codec = audio.codec_name;
  const ext = voice ? (["h264","hevc","av1","mpeg4","vp9"].includes(video.codec_name) ? "mp4" : "mkv") :
    ["aac", "alac"].includes(codec) ? "m4a" :
    codec === "opus" || codec === "vorbis" ? "ogg" :
    codec === "mp3" ? "mp3" : "mka";
  const name = file.name.replace(/\.[^.]+$/, "") + (voice ? ".isolated." : ".") + ext;
  const path = "/audio." + ext;
  let directory, entry, access, key;
  try {
    try {
      const root = await navigator.storage.getDirectory();
      directory = await root.getDirectoryHandle("quicksub-extract", { create: true });
      // Recover abandoned extractions after a tab or browser was closed.
      for await (const [id, item] of directory.entries()) {
        if (item.kind === "file" && Date.now() - (await item.getFile()).lastModified > 7 * 86400000)
          await directory.removeEntry(id).catch(() => {});
      }
      key = crypto.randomUUID();
      entry = await directory.getFileHandle(key, { create: true });
      access = await entry.createSyncAccessHandle();
    } catch {
      if (key && directory) await directory.removeEntry(key).catch(() => {});
      key = null;
      if (file.size > 64 * 1024 * 1024)
        throw new Error("Allow temporary browser storage to extract audio from this large file.");
    }
    let flush = () => {};
    if (access) {
      const buffer = new Uint8Array(1024 * 1024);
      let base = 0, used = 0;
      flush = () => {
        if (used && access.write(buffer.subarray(0, used), { at: base }) !== used)
          throw new Error("Temporary storage is full.");
        used = 0;
      };
      fs.writeFile(path, new Uint8Array());
      const node = fs.lookupPath(path).node;
      node.stream_ops = { ...node.stream_ops, write(stream, source, offset, length, position) {
        if (position !== base + used) flush();
        let copied = 0;
        while (copied < length) {
          if (!used) base = position + copied;
          const n = Math.min(length - copied, buffer.length - used);
          buffer.set(source.subarray(offset + copied, offset + copied + n), used);
          copied += n;
          used += n;
          if (used === buffer.length) flush();
        }
        node.usedBytes = Math.max(node.usedBytes, position + length);
        return length;
      }};
    }
    core.reset();
    let last = -1;
    core.setProgress(({progress}) => {
      const percent = Math.min(99, Math.floor(progress * 100));
      if (percent > last) { last = percent; self.postMessage({ percent }); }
    });
    const output = voice ? ["-i", "/in/voice.wav", "-map", "0:" + video.index, "-map", "1:a:0",
      "-c:v", "copy", "-c:a", ext === "mp4" ? "aac" : "pcm_f32le",
      ...(ext === "mp4" ? ["-b:a", "96k"] : [])] :
      ["-map", "0:" + audio.index, "-c:a", "copy", "-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact"];
    if (core.exec("-v", "error", ...input, ...output, path) !== 0)
      throw new Error((voice ? "Video export failed. " : "Lossless audio extraction failed. ") + errors.join(" "));
    if (access) { flush(); access.flush(); access.close(); access = null; }
    const blob = key ? await entry.getFile() : new Blob([fs.readFile(path)]);
    if (!blob.size) throw new Error("The extracted audio track is empty.");
    const offset = Math.max(0, (Number(audio.start_time) || 0) - (Number(info.format.start_time) || 0));
    return { file: blob, audioName: name, offset, key };
  } catch (error) {
    if (access) access.close();
    if (key) await directory.removeEntry(key).catch(() => {});
    throw error;
  }
}
let indexed;
self.onmessage = async ({data}) => {
  try {
    if (data.voice) {
      self.postMessage(await extract(data.file, data.voice));
      return;
    }
    if (data.part) {
      const bytes = indexed.slice(data.part.start, data.part.end);
      self.postMessage({ start: data.part.start, bytes }, [bytes]);
      return;
    }
    if (!data.legacy) {
      if (standaloneAudio(data.file)) {
        self.postMessage({file: data.file, audioName: data.file.name, offset: 0, direct: true});
        return;
      }
      try { const {indexAudio} = await import("./mp4-audio.js"); indexed = await indexAudio(data.file); }
      catch { indexed = null; } // An unfamiliar movie index uses the general demuxer.
    }
    if (indexed) {
      self.postMessage({ indexed: true, size: indexed.size, offset: indexed.offset,
        audioName: data.file.name.replace(/\.[^.]+$/, "") + ".m4a" });
    } else self.postMessage(await extract(data.file));
  } catch (error) { self.postMessage({ error: error.message, start: data.part?.start }); }
};
