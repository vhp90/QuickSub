// Both sources use the recording timeline. Only the selected source plays.
export function createPlayback(onError) {
  const el = id => document.getElementById(id);
  const voice = el("voice-player"), rail = el("timeline"), play = el("audio-play");
  let source = null, selected = null, position = 0, mark = 0, scrubbing = false;
  let voiceReady = false, voiceFailed = false, knownDuration = 0;
  const deferred = new Map();

  function clock(seconds) {
    const whole = Math.floor(Math.max(0, seconds));
    const hours = Math.floor(whole / 3600);
    const minutes = String(Math.floor(whole / 60) % 60);
    return (hours ? hours + ":" + minutes.padStart(2, "0") : minutes) +
      ":" + String(whole % 60).padStart(2, "0");
  }
  function draw() {
    const duration = [selected?.duration, source?.duration, knownDuration].find(d => Number.isFinite(d) && d > 0) || 0;
    const t = scrubbing ? Number(rail.value) : position;
    rail.max = duration;
    rail.disabled = !duration;
    if (!scrubbing) rail.value = Math.min(t, duration);
    rail.style.setProperty("--played", (duration ? 100 * Math.min(t, duration) / duration : 0) + "%");
    rail.setAttribute("aria-valuetext", clock(t) + (duration ? " of " + clock(duration) : ""));
    el("elapsed").textContent = clock(t);
    el("duration").textContent = duration ? clock(duration) : "–:––";
    el("mark-time").textContent = clock(mark);
    const playing = selected && !selected.paused && !selected.ended;
    play.classList.toggle("playing", Boolean(playing));
    play.setAttribute("aria-label", playing ? "Pause" : "Play");
    play.disabled = el("replay").disabled = !selected;
    el("listen-original").setAttribute("aria-pressed", String(Boolean(source && selected === source)));
    el("listen-voice").setAttribute("aria-pressed", String(selected === voice));
  }
  function align(track, time) {
    if (!track) return;
    if (!track.readyState) {
      deferred.set(track, time);
      return;
    }
    deferred.delete(track);
    track.currentTime = Number.isFinite(track.duration) ? Math.min(time, track.duration) : time;
  }
  function seek(time, remember = true) {
    position = Math.max(0, time);
    if (remember) mark = position;
    align(source, position);
    if (voiceReady && !voiceFailed) align(voice, position);
    draw();
  }
  function start() {
    const track = selected;
    if (!track) return;
    track.playbackRate = Number(el("play-speed").value);
    track.play().catch(error => {
      if (track === selected && error.name !== "AbortError") onError("Playback failed. " + error.message);
    });
  }
  function select(track) {
    if (!track || selected === track) return;
    const playing = selected && !selected.paused && !selected.ended;
    if (selected?.readyState && !deferred.has(selected)) position = selected.currentTime;
    selected?.pause();
    selected = track;
    align(track, position);
    if (!track.readyState && !playing) track.load();
    if (playing) start();
    draw();
  }
  el("listen-original").onclick = () => select(source);
  el("listen-voice").onclick = () => select(voice);
  play.onclick = () => { if (selected?.paused) start(); else selected?.pause(); };
  el("replay").onclick = () => { seek(mark, false); start(); };
  el("play-speed").onchange = () => { if (selected) selected.playbackRate = Number(el("play-speed").value); };
  rail.oninput = () => { scrubbing = true; draw(); };
  rail.onchange = () => { scrubbing = false; seek(Number(rail.value)); };
  rail.onpointercancel = () => { scrubbing = false; draw(); };
  rail.onkeydown = event => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const delta = (event.shiftKey ? 1 : 5) * (event.key === "ArrowLeft" ? -1 : 1);
    seek(Math.min(Number(rail.max), position + delta));
  };
  for (const track of [el("player"), el("audio-player"), voice]) {
    track.addEventListener("loadedmetadata", () => {
      if (deferred.has(track)) align(track, deferred.get(track));
      draw();
    });
    for (const event of ["timeupdate", "play", "pause", "ended", "durationchange"]) {
      track.addEventListener(event, () => {
        if (track !== selected) return;
        if (track.readyState && !deferred.has(track)) position = track.currentTime;
        draw();
      });
    }
  }
  voice.addEventListener("error", () => {
    if (!voice.getAttribute("src")) return;
    voiceFailed = true;
    if (selected === voice) { selected = source; align(source, position); }
    el("listen-voice").disabled = true;
    el("voice-status").hidden = false;
    el("voice-status").textContent = "Isolated audio unavailable";
    draw();
  });
  return {
    seek,
    reset() {
      selected?.pause();
      source = selected = null;
      position = mark = knownDuration = 0;
      scrubbing = voiceReady = voiceFailed = false;
      deferred.clear();
      draw();
    },
    update(original, showVoice, ready, message, duration) {
      const wasVoice = selected === voice;
      source = original;
      voiceReady = ready;
      knownDuration = duration || 0;
      selected = (wasVoice || !source) && ready && !voiceFailed ? voice : source;
      el("transport").hidden = !source && !showVoice;
      el("listen-original").disabled = !source;
      el("listen-voice").hidden = !showVoice;
      el("listen-voice").disabled = !ready || voiceFailed;
      el("voice-status").hidden = !showVoice || (ready && !voiceFailed);
      el("voice-status").textContent = voiceFailed ? "Isolated audio unavailable" : message;
      draw();
    }
  };
}
