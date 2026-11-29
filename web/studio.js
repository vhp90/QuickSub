import {createPlayback} from "./playback.js";

const $ = (id) => document.getElementById(id);
const mediaAccept = $("file").accept;
const state = {
  job: null,
  file: null,
  preview: null,
  config: null,
  jobs: [],
  page: 0,
  view: 0,
  busy: false,
  loaded: "",
  historyOpen: false,
  previewFailed: false,
  opening: "",
};
let timer;
let prepared;
let exportedVideo = null;
let audioOnly = false;
const player = () => $(audioOnly ? "audio-player" : "player");
async function releaseAudio() {
  prepared?.worker?.terminate();
  const key = prepared?.key;
  prepared = null;
  if (key) {
    const root = await navigator.storage.getDirectory();
    const folder = await root.getDirectoryHandle("quicksub-extract");
    await folder.removeEntry(key);
  }
}
async function prepareAudio(file) {
  if (prepared) return prepared;
  setStage("Reading audio tracks on this device");
  const worker = new Worker("/extract-worker.js", { type: "module" });
  try {
    prepared = await new Promise((resolve, reject) => {
      worker.onmessage = ({data}) => {
        if ("percent" in data) setStage("Extracting audio on this device", data.percent + "%", data.percent, 100);
        else if (data.error) reject(new Error(data.error));
        else resolve(data);
      };
      worker.onerror = () => reject(new Error("The audio extractor could not start. Reload this page and try again."));
      worker.postMessage({ file, legacy: !!state.job && !state.job.indexedAudio && !state.job.directAudio });
    });
    if (prepared.indexed) {
      prepared.worker = worker;
      const pending = new Map();
      let readError;
      worker.onmessage = ({data}) => {
        const read = pending.get(data.start);
        if (!read) return;
        pending.delete(data.start);
        if (data.error) read.reject(new Error(data.error));
        else read.resolve(data.bytes);
      };
      worker.onerror = () => {
        readError = new Error("Could not read audio from the selected file.");
        for (const read of pending.values()) read.reject(readError);
        pending.clear();
        worker.terminate();
        prepared = null;
      };
      prepared.file = {
        size: prepared.size,
        slice(start, end) {
          if (readError) return Promise.reject(readError);
          return new Promise((resolve, reject) => {
            pending.set(start, { resolve, reject });
            worker.postMessage({ part: { start, end } });
          });
        }
      };
    }
    return prepared;
  } finally { if (!prepared?.indexed) worker.terminate(); }
}


async function api(path, options = {}) {
  const response = await fetch("/api/" + path, {
    ...options,
    headers: {
      "x-quicksub": "studio",
      ...(options.json ? { "Content-Type": "application/json" } : {}),
      ...options.headers,
    },
    body: options.json ? JSON.stringify(options.json) : options.body,
  });
  if (!response.ok) {
    if (response.status === 401) location.assign("/login" + location.hash);
    let reason = response.statusText;
    try {
      const data = await response.json();
      reason = typeof data.detail === "string" ? data.detail : reason;
    } catch {}
    throw Object.assign(new Error(reason || "Request failed"), {
      status: response.status,
    });
  }
  return response.status === 204 ? null : response.json();
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}
function listen(id, event, action) {
  $(id).addEventListener(event, async (...args) => {
    try {
      await action(...args);
    } catch (error) {
      showError(error.message);
    }
  });
}
const jobPath = () => "jobs/" + state.job.id;
const active = (job) =>
  job && !["Complete", "Failed", "Uploading", "Cancelled", "Deletion pending"].includes(job.progress.stage);
const sizeLabel = (n) =>
  n >= 2 ** 30
    ? (n / 2 ** 30).toFixed(2) + " GiB"
    : (n / 2 ** 20).toFixed(1) + " MiB";
function timecode(ms) {
  const sec = Math.floor(ms / 1000);
  return (
    [Math.floor(sec / 3600), Math.floor(sec / 60) % 60, sec % 60]
      .map((n) => String(n).padStart(2, "0"))
      .join(":") +
    "." +
    String(ms % 1000).padStart(3, "0")
  );
}
function node(tag, text, cls) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}

function historyOpen(open) {
  state.historyOpen = open;
  $("sidebar").classList.toggle("open", open);
  $("history-toggle").setAttribute("aria-expanded", String(open));
}
function renderHistory() {
  const list = $("jobs");
  list.replaceChildren();
  if (!state.jobs.length)
    list.append(node("p", "No jobs yet.", "history-empty"));
  for (const job of state.jobs) {
    const btn = node(
      "button",
      undefined,
      "job" + (state.job?.id === job.id ? " active" : ""),
    );
    btn.disabled = state.busy;
    btn.append(node("strong", job.name), node("small", job.progress.stage));
    btn.onclick = () => openJob(job.id).catch((e) => showError(e.message));
    list.append(btn);
  }
}
async function history() {
  state.jobs = await api("jobs?sidebar=true");
  renderHistory();
}
function remember(job) {
  const i = state.jobs.findIndex((j) => j.id === job.id);
  if (i < 0) state.jobs.unshift(job);
  else state.jobs[i] = job;
  renderHistory();
}
const playback = createPlayback(showError);
function clearMedia() {
  if (exportedVideo) URL.revokeObjectURL(exportedVideo);
  exportedVideo = null;
  $("saved-video").removeAttribute("href");
  $("saved-video").hidden = true;
  playback.reset();
  const voice = $("voice-player");
  voice.pause();
  voice.removeAttribute("src");
  voice.load();
  void releaseAudio().catch(() => {});
  player().pause();
  player().removeAttribute("src");
  player().load();
  if (state.preview?.startsWith("blob:")) URL.revokeObjectURL(state.preview);
  state.preview = null;
  state.file = null;
  state.previewFailed = false;
}
const legacySourceOptions = [...$("source").options].map(option => [option.value, option.text]);
function usesCrisper() {
  return $("task").value === "subtitles" && $("asr-model").value === "crisper";
}
function updateModelLanguages() {
  if (!state.config) return;
  const crisper = usesCrisper();
  const languages = state.config.crisperLanguages;
  const byName = ([, a], [, b]) => a.localeCompare(b);
  const speech = crisper
    ? [["auto", "Detect automatically"], ...Object.entries(languages).sort(byName)]
    : Object.entries(state.config.speechLanguages);
  const sources = crisper
    ? [["auto", "Use transcription language"], ...Object.entries({...languages, ...state.config.languages}).sort(byName)]
    : legacySourceOptions;
  for (const [id, choices] of [["speech", speech], ["source", sources]]) {
    $(id).replaceChildren(...choices.map(([code, name]) => new Option(name, code)));
  }
}
function reset(openingId = "") {
  clearTimeout(timer);
  state.view++;
  state.job = null;
  $("task").value = "subtitles";
  $("asr-model").value = "firered";
  $("crisper-mode").value = "intended";
  updateModelLanguages();
  state.opening = openingId;
  state.page = 0;
  state.loaded = "";
  clearMedia();
  showError("");
  window.history.replaceState(null, "", location.pathname + (openingId ? "#" + openingId : ""));
  $("file").value = "";
  $("isolate").checked = false;
  $("passes").value = "1";
  $("translate").checked = false;
  $("source").value = "auto";
  $("speech").value = "auto";
  $("target").value = "en";
  $("hide").checked = false;
  $("rows").replaceChildren();
  historyOpen(false);
  render();
  renderHistory();
}
function setJob(job, options = false) {
  state.job = job;
  const previewPath = state.previewFailed
    ? (state.previewFailed !== "pcm" && job.pcmReady ? "media?pcm=true" : null)
    : job.audioPreview;
  if (job.token && previewPath && !state.preview) {
    audioOnly = true;
    state.preview = "/api/" + jobPath() + "/" + previewPath;
    player().src = state.preview;
    state.previewFailed = false;
    for (const button of $("rows").querySelectorAll(".timecode")) button.disabled = false;
  }
  if (options) {
    $("task").value = job.task || "subtitles";
    $("asr-model").value = job.asrModel || "firered";
    $("crisper-mode").value = job.crisperMode || "intended";
    updateModelLanguages();
    $("speech").value = job.speech || "auto";
    $("isolate").checked = job.isolate;
    $("passes").value = String(job.isolationPasses || 1);
    $("translate").checked = Boolean(job.target);
    $("target").value = job.target || "en";
    $("source").value = job.source;
  }
  window.history.replaceState(null, "", "#" + job.id);
  remember(job);
}
async function openJob(id, configReady) {
  reset(id);
  setStage("Opening project");
  const view = state.view;
  let job;
  try {
    [job] = await Promise.all([api("jobs/" + id + "?firstPage=true"), configReady]);
  } catch (error) {
    if (view !== state.view) return;
    reset();
    throw error;
  }
  if (view !== state.view) return;
  state.opening = "";
  setJob(job, true);
  await update();
}

function setStage(text, detail = "", value = 0, total = 0) {
  $("status").hidden = !text;
  $("stage").textContent = text;
  $("status-detail").textContent = detail;
  $("progress").hidden =
    !text || ["Complete", "Failed", "Cancelled", "Uploading paused"].includes(text);
  if (total) {
    $("progress").max = total;
    $("progress").value = value;
  } else $("progress").removeAttribute("value");
}
function exportLink(id, available) {
  const a = $(id);
  if (available) a.href = "/api/" + jobPath() + "/export/" + id;
  else a.removeAttribute("href");
  a.setAttribute("aria-disabled", String(!available));
}
function render() {
  const task = $("task").value;
  const srt = task === "translate-srt", isolateOnly = task === "isolate";
  const j = state.job,
    file = state.file,
    stage = j?.progress.stage;
  const uploading = stage === "Uploading",
    running = active(j),
    locked = state.busy || Boolean(state.opening) || running || stage === "Deletion pending";
  const original = j?.original,
    tr = j?.translated;
  $("task").disabled = !state.config || !!j || locked;
  $("file").accept = srt ? ".srt" : mediaAccept;
  $("speech").closest("label").hidden = task !== "subtitles";
  $("asr-model").closest("label").hidden = task !== "subtitles";
  $("asr-model").disabled = $("crisper-mode").disabled = $("task").disabled;
  $("crisper-mode").closest("label").hidden = !usesCrisper();
  $("style-hint").textContent = $("crisper-mode").value === "verbatim"
    ? "Keep fillers, false starts and vocal events in the source used for translation."
    : "Format numbers and omit hesitations in the source used for translation.";
  $("isolate").closest("label").hidden = task !== "subtitles";
  $("translate").closest("label").hidden = task !== "subtitles";
  $("speech-hint").hidden = task !== "subtitles";
  $("speech-hint").textContent = usesCrisper()
    ? "Auto detects one spoken language for this recording."
    : "Speech recognition supports English and Chinese, including mixed speech.";
  document.querySelector(".captions").hidden = isolateOnly;
  $("download-voice").hidden = !j?.isolatedReady;
  const videoSource = j?.indexedAudio || (j?.audioName && j.audioName !== j.name) ||
    /\.(mp4|m4v|mov|mkv|avi|webm|wmv|ts|mts|m2ts|mpg|mpeg|vob|flv|3gp)$/i.test(j?.name || "");
  $("export-video").hidden = !isolateOnly || !videoSource || !j?.isolatedReady || Boolean(exportedVideo);
  $("export-video").disabled = state.busy;
  $("export-video").textContent = file ? "Download video with isolated audio" : "Select original video to download cleaned copy";
  if (j?.isolatedReady) $("download-voice").href = "/api/" + jobPath() + "/media?isolated=true&download=true";
  $("download-compact").hidden = !j?.isolatedReady;
  if (j?.isolatedReady) $("download-compact").href = $("download-voice").href + "&compact=true";
  const readyToTranslate =
    original &&
    $("translate").checked &&
    (!tr || j.untranslated || j.target !== $("target").value || j.source !== $("source").value);
  $("new").disabled = state.busy;
  $("refresh").disabled = state.busy;
  $("delete").hidden = !j || state.busy;
  $("cancel-job").hidden = !running || state.busy;
  $("isolate").disabled = !!j || locked;
  $("passes-field").hidden = !$("isolate").checked || srt;
  $("passes").disabled = !!j || locked;
  $("speech").disabled = !!j || locked;
  const observations = j?.language?.observations || [];
  $("detected").hidden = !observations.length;
  $("detected").textContent =
    "Speech samples · " + observations.map(x => {
      const code = x.label.split(" ")[0];
      let name = x.label;
      try {
        name = x.label === "zh yue" ? "Cantonese" :
          (new Intl.DisplayNames(["en"], {type:"language"}).of(code) || code);
      } catch {} // Keep raw acoustic labels that the browser cannot localize.
      const when = Number.isFinite(x.startMs) ? timecode(x.startMs).split(".")[0] + " " : "";
      return when + name + " " + Math.round(x.confidence * 100) + "%";
    }).join(" · ");
  $("translate").disabled = locked || (j && !original);
  $("target").disabled = $("source").disabled = $("translate").disabled;
  $("language-options").hidden = !$("translate").checked;
  $("filename").textContent = j?.name || file?.name ||
    (state.opening ? state.jobs.find(item => item.id === state.opening)?.name || "Saved project" : "No file selected");
  $("fileinfo").textContent =
    j || file
      ? sizeLabel(j?.size || file.size)
      : srt ? "SubRip subtitles (.srt)" : "Only audio is uploaded.";
  $("replace").hidden = !file || !!j || locked;
  $("player").hidden = !state.preview || audioOnly;
  $("monitor").hidden = Boolean(state.preview && audioOnly);
  const voice = $("voice-player");
  const voiceMessage = ["Failed", "Cancelled"].includes(stage) ? "Isolation unavailable" :
    stage === "Isolating voice" ? "Isolating voice…" : "Available after voice isolation";
  if (j?.isolatedReady && !voice.getAttribute("src")) voice.src = "/api/" + jobPath() + "/media?isolated=true";
  playback.update(state.preview ? player() : null, $("isolate").checked && Boolean(file || j),
                  Boolean(j?.isolatedReady), voiceMessage, j?.duration);
  $("prompt").hidden = Boolean(state.preview);
  $("drop-title").textContent = srt && j?.token ? j.name : state.opening ? "Opening project…" : state.previewFailed
    ? "Preview unavailable for this format"
    : j
      ? uploading
        ? "Select the same file to resume"
        : "Source uploaded"
      : srt ? (file ? file.name : "Drop an SRT file here") : file
        ? "Media selected"
        : "Drop video or audio here";
  $("choose").hidden = Boolean(state.opening) || (!!j && !uploading);
  $("choose").disabled = locked;
  $("generate").querySelector("span").textContent =
    ["Failed", "Cancelled"].includes(stage) && !original
      ? "Retry job"
      : readyToTranslate
        ? "Translate captions"
        : uploading
          ? "Resume upload"
          : isolateOnly ? "Isolate voice" : srt ? "Translate subtitles" : "Generate subtitles";
  $("generate").disabled =
    !state.config || (isolateOnly && stage === "Complete") ||
    locked ||
    (original
      ? !readyToTranslate
      : !file && !["Failed", "Cancelled"].includes(stage));
  exportLink("original", Boolean(original));
  exportLink("translated", Boolean(tr));
  $("translated").lastChild.textContent = j?.untranslated ? "Partial SRT" : j?.reviewed ? "Reviewed SRT" : "Translated SRT";
  $("cue-tools").hidden = !tr;
  $("rows").classList.toggle("hide-original", Boolean(tr && $("hide").checked));
  $("count").textContent = original ? String(original.count) : "";
  $("empty").hidden = Boolean(original?.count || state.opening);
  $("empty").querySelector("strong").textContent = original
    ? "No speech detected"
    : "No captions yet";
  $("empty").querySelector("small").textContent = original
    ? "The original subtitle track is empty."
    : "Generated subtitles will appear here.";
  $("paging").hidden = !(original?.pages > 1);
  $("prev").disabled = state.page === 0;
  $("next").disabled = state.page + 1 >= (original?.pages || 0);
  $("page").textContent =
    "Page " + (state.page + 1) + " of " + (original?.pages || 1);
  if (!state.busy) {
    const p = j?.progress;
    const detail = p?.total
      ? Math.min(100, Math.floor((100 * p.done) / p.total)) + "%"
      : "";
    setStage(
      uploading ? "Uploading paused" : stage || "",
      detail,
      p?.done,
      p?.total,
    );
    if (p?.error) showError(p.error);
  }
}
async function loadRows() {
  const j = state.job;
  if (!j?.original?.pages) return;
  const stamp = [j.id, state.page, j.token, j.translated, j.untranslated, j.target, j.source].join("/");
  if (stamp === state.loaded) return;
  const view = state.view,
    page = state.page;
  const cues = page === 0 && j.firstCues ? j.firstCues : await api(jobPath() + "/cues/" + page);
  if (state.view !== view || state.page !== page || state.job !== j) return;
  state.loaded = stamp;
  const fragment = document.createDocumentFragment();
  for (const cue of cues) {
    const row = node("article", undefined, "cue");
    const timing = node(
      "button",
      timecode(cue.start) + " – " + timecode(cue.end),
      "timecode",
    );
    timing.disabled = !state.preview && !j.isolatedReady;
    timing.title = "Seek to this caption";
    timing.onclick = () => {
      playback.seek(cue.start / 1000);
    };
    const content = node("div");
    content.append(node("p", cue.text, "original-text"));
    if (cue.translation === null)
      content.append(node("p", "Untranslated · " + cue.text, "translation"));
    else if (cue.translation !== undefined)
      content.append(node("p", cue.translation, "translation"));
    if (cue.review) content.append(node("small", "Review wording or timing"));
    row.append(timing, content);
    fragment.append(row);
  }
  $("rows").replaceChildren(fragment);
}
async function update() {
  render();
  try {
    await loadRows();
  } finally {
    schedule();
  }
}
function schedule() {
  clearTimeout(timer);
  if (!active(state.job) || state.busy) return;
  const view = state.view;
  timer = setTimeout(
    async () => {
      try {
        const job = await api(jobPath());
        if (view !== state.view) return;
        showError("");
        setJob(job);
        await update();
      } catch (e) {
        if (view === state.view) {
          showError("Could not refresh this job. " + e.message);
          schedule();
        }
      }
    },
    document.hidden ? 12000 : 4000,
  );
}

function pick(file) {
  if (
    !file ||
    state.busy || state.opening ||
    (state.job && state.job.progress.stage !== "Uploading")
  )
    return;
  if (!file.size) throw new Error("Choose a non-empty media file.");
  if ($("task").value === "translate-srt" && !file.name.toLowerCase().endsWith(".srt"))
    throw new Error("Choose a SubRip (.srt) file.");
  if (
    state.job &&
    (file.name !== state.job.name || file.size !== (state.job.sourceBytes || state.job.size))
  )
    throw new Error("Resume with the same source file, or start a new job.");
  clearMedia();
  state.file = file;
  if ($("task").value === "translate-srt") { showError(""); render(); return; }
  audioOnly = file.type.startsWith("audio/");
  state.preview = URL.createObjectURL(file);
  player().src = state.preview;
  showError("");
  render();
}
async function upload(file, fresh) {
  const path = jobPath(),
    chunk = state.config.partBytes;
  const receipts = fresh ? {} : await api(path + "/parts");
  const parts = Math.ceil(file.size / chunk);
  let done = 0, next = 0, failure;
  async function transfer(i) {
    const start = i * chunk;
    const end = Math.min(start + chunk, file.size);
    const part = await file.slice(start, end);
    const bytes = part instanceof Blob ? await part.arrayBuffer() : part;
    if (bytes.byteLength !== end - start) throw new Error("Incomplete audio upload part.");
    const hash = await crypto.subtle.digest(
      "SHA-256",
      bytes,
    );
    const digest = Array.from(new Uint8Array(hash), (n) =>
      n.toString(16).padStart(2, "0"),
    ).join("");
    if (Object.hasOwn(receipts, i)) {
      if (receipts[i] !== digest)
        throw new Error("The selected file differs from the uploaded parts.");
    } else {
      for (let retry = 0; ; retry++) {
        try {
          await api(path + "/parts/" + i, {
            method: "PUT",
            headers: { "x-content-sha256": digest },
            body: bytes,
          });
          break;
        } catch (error) {
          if (
            retry === 2 ||
            (error.status && error.status < 500 && error.status !== 429)
          )
            throw error;
          await new Promise((r) => setTimeout(r, 1000 * (retry + 1)));
        }
      }
    }
    done += end - start;
    setStage(
      "Uploading",
      sizeLabel(done) + " / " + sizeLabel(file.size),
      done,
      file.size,
    );
  }
  async function lane() {
    while (!failure && next < parts) {
      try { await transfer(next++); }
      catch (error) { failure ??= error; }
    }
  }
  const concurrency = navigator.deviceMemory <= 2 ? 2 : 4;
  await Promise.all(Array.from({length: Math.min(concurrency, parts)}, lane));
  if (failure) throw failure;
}
async function generate() {
  if (state.busy) return;
  state.busy = true;
  showError("");
  render();
  renderHistory();
  try {
    const target = $("translate").checked ? $("target").value : null;
    const source = $("source").value;
    if (state.job?.original && target) {
      setStage("Submitting translation");
      setJob(
        await api(jobPath() + "/translate", {
          method: "POST",
          json: { target, source },
        }),
        true,
      );
    } else {
      let audio;
      if (!state.job || state.job.progress.stage === "Uploading") {
        audio = $("task").value === "translate-srt" ? {file: state.file, audioName: state.file.name} : await prepareAudio(state.file);
        if (state.job && (!state.job.audioName && audio.audioName !== state.file.name || state.job.size !== audio.file.size ||
            state.job.audioName && state.job.audioName !== audio.audioName))
          throw new Error("This upload does not match the saved audio. Start a new project with this file.");
      }
      const fresh = !state.job;
      if (fresh) {
        setJob(
          await api("jobs", {
            method: "POST",
            json: {
              name: state.file.name,
              task: $("task").value,
              ...($("task").value === "subtitles" ? {
                asrModel: $("asr-model").value, speech: $("speech").value,
                ...(usesCrisper() ? {crisperMode: $("crisper-mode").value} : {}),
              } : {}),
              size: audio.file.size,
              sourceBytes: state.file.size,
              indexedAudio: Boolean(audio.indexed),
              directAudio: Boolean(audio.direct),
              audioName: audio.audioName,
              audioOffset: audio.offset,
              isolate: $("isolate").checked,
              isolationPasses: Number($("passes").value),
              target,
              source,
            },
          }),
          true,
        );
      }
      if (state.job.progress.stage === "Uploading") {
        setStage("Uploading", "", 0, audio.file.size);
        await upload(audio.file, fresh);
        await releaseAudio().catch(() => {});
      }
      setStage("Submitting job");
      setJob(await api(jobPath() + "/start", { method: "POST" }), true);
    }
  } finally {
    state.busy = false;
    renderHistory();
    await update();
  }
}

listen("choose", "click", () => $("file").click());
listen("replace", "click", () => $("file").click());
listen("file", "change", () => pick($("file").files[0]));
listen("monitor", "dragover", (e) => {
  e.preventDefault();
  $("monitor").classList.add("drag");
});
listen("monitor", "dragleave", () => $("monitor").classList.remove("drag"));
listen("monitor", "drop", (e) => {
  e.preventDefault();
  $("monitor").classList.remove("drag");
  pick(e.dataTransfer.files[0]);
});
for (const id of ["player", "audio-player"]) listen(id, "error", () => {
  if ($(id) !== player() || !player().getAttribute("src")) return;
  if (state.preview?.endsWith("/media") && state.job?.pcmReady) {
    state.preview += "?pcm=true";
    player().src = state.preview;
    return;
  }
  if (state.preview) {
    if (state.preview.startsWith("blob:")) URL.revokeObjectURL(state.preview);
    state.previewFailed = state.preview.endsWith("?pcm=true") ? "pcm" : "source";
    state.preview = null;
    render();
    for (const button of $("rows").querySelectorAll(".timecode"))
      button.disabled = !state.job?.isolatedReady;
  }
});
listen("isolate", "change", render);
async function exportCleanVideo(file) {
  const job = state.job;
  if (!job?.isolatedReady || state.busy || !file) return;
  if (file.name !== job.name || file.size !== job.sourceBytes)
    throw new Error("Select the same original video used for this project.");
  state.busy = true;
  render(); renderHistory(); showError("");
  let folder, key, writer, worker;
  try {
    setStage("Downloading isolated audio");
    const url = "/api/" + jobPath() + "/media?isolated=true";
    const head = await fetch(url, {method: "HEAD"});
    const size = Number(head.headers.get("Content-Length"));
    if (!head.ok || !size) throw new Error("Could not read the isolated track.");
    let entry;
    const chunks = [];
    try {
      const root = await navigator.storage.getDirectory();
      folder = await root.getDirectoryHandle("quicksub-extract", {create:true});
      key = crypto.randomUUID();
      entry = await folder.getFileHandle(key, {create:true});
      writer = await entry.createWritable();
    } catch {
      if (size > 64 * 1024 * 1024) throw new Error("Temporary browser storage is required to export this long recording.");
    }
    for (let pos = 0; pos < size;) {
      const end = Math.min(size, pos + state.config.partBytes);
      const response = await fetch(url, {headers:{Range:"bytes=" + pos + "-" + (end - 1)}});
      if (response.status !== 206) throw new Error("Could not download the isolated audio. Try again.");
      const bytes = await response.blob();
      if (bytes.size !== end - pos) throw new Error("Incomplete isolated audio download.");
      if (writer) await writer.write(bytes); else chunks.push(bytes);
      pos = end;
      setStage("Downloading isolated audio", sizeLabel(pos) + " / " + sizeLabel(size), pos, size);
    }
    let voice;
    if (writer) { await writer.close(); writer = null; voice = await entry.getFile(); }
    else voice = new Blob(chunks);
    setStage("Creating cleaned video");
    worker = new Worker("/extract-worker.js", {type:"module"});
    const output = await new Promise((resolve, reject) => {
      worker.onerror = () => reject(new Error("Video export stopped. Check available device storage and try again."));
      worker.onmessage = ({data}) => {
        if (data.error) reject(new Error(data.error));
        else if ("percent" in data) setStage("Creating cleaned video", data.percent + "%", data.percent, 100);
        else resolve(data);
      };
      worker.postMessage({file, voice});
    });
    exportedVideo = URL.createObjectURL(output.file);
    const save = $("saved-video");
    save.href = exportedVideo; save.download = output.audioName; save.hidden = false;
    save.click();
  } finally {
    worker?.terminate();
    if (writer) await writer.abort().catch(() => {});
    if (folder && key) await folder.removeEntry(key).catch(() => {});
    state.busy = false;
    render(); renderHistory(); schedule();
  }
}
listen("export-video", "click", () => {
  if (state.file) return exportCleanVideo(state.file);
  $("original-video").value = "";
  $("original-video").click();
});
listen("original-video", "change", () => exportCleanVideo($("original-video").files[0]));
listen("task", "change", () => {
  updateModelLanguages();
  const wantsSrt = $("task").value === "translate-srt";
  if (state.file && wantsSrt !== state.file.name.toLowerCase().endsWith(".srt")) {
    clearMedia();
    $("file").value = "";
  }
  $("isolate").checked = $("task").value === "isolate";
  $("translate").checked = $("task").value === "translate-srt";
  showError("");
  render();
});
listen("asr-model", "change", () => {
  updateModelLanguages();
  render();
});
listen("crisper-mode", "change", render);
listen("translate", "change", render);
listen("speech", "change", () => {
  const speech = $("speech").value;
  $("source").value =
    usesCrisper() ? "auto" : speech === "en" ? "en" : speech.startsWith("zh") ? "zh-cn" : "auto";
  render();
});
listen("target", "change", render);
listen("source", "change", render);
listen("hide", "change", render);
listen("new", "click", () => reset());
listen("refresh", "click", history);
listen("generate", "click", generate);
listen("history-toggle", "click", () => historyOpen(!state.historyOpen));
listen("prev", "click", async () => {
  state.page--;
  await update();
});
listen("next", "click", async () => {
  state.page++;
  await update();
});
listen("cancel-job", "click", async () => {
  const path = jobPath();
  const view = ++state.view;
  clearTimeout(timer);
  showError("");
  try {
    const job = await api(path + "/cancel", { method: "POST" });
    if (view === state.view) setJob(job);
  } finally {
    if (view === state.view) await update();
  }
});
listen("delete", "click", () => $("confirm").showModal());
listen("keep", "click", () => $("confirm").close());
listen("remove", "click", async () => {
  $("confirm").close();
  const view = ++state.view;
  clearTimeout(timer);
  try { await api(jobPath(), { method: "DELETE" }); }
  catch (error) { if (view === state.view) schedule(); throw error; }
  if (view !== state.view) return;
  reset();
  await history();
});
document.addEventListener("visibilitychange", schedule);
window.addEventListener("hashchange", () => {
  const id = location.hash.slice(1);
  if (state.busy) {
    window.history.replaceState(null, "", location.pathname + (state.job ? "#" + state.job.id : ""));
  } else if (!id) reset();
  else if (/^[0-9a-f-]{36}$/i.test(id) && state.job?.id !== id && state.opening !== id)
    openJob(id).catch(error => showError(error.message));
});
async function configure() {
  state.config = await api("config");
  updateModelLanguages();
  for (const [code, name] of Object.entries(state.config.languages))
    $("target").add(new Option(name, code));
  $("target").value = "en";
}
try {
  const id = location.hash.slice(1);
  const ready = configure();
  if (/^[0-9a-f-]{36}$/i.test(id)) {
    try { await openJob(id, ready); }
    catch (error) { setStage(""); showError(error.message); }
  } else {
    await ready;
    render();
  }
  await history();
} catch (error) {
  showError(error.message);
}
