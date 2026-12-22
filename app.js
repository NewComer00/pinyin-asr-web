import { extractHanzi, alignTranscript } from "./align.js?v=20261222c";
import { translate, normalizeLocale } from "./i18n.js?v=20261222c";
// PinyinASR Web Demo — recording, decoding, ONNX Runtime Web worker, pinyin + timestamps.
const SAMPLE_RATE = 16000;
const MAX_DURATION_SECONDS = 60;
const FRAME_SECONDS = 0.02;

const $ = (id) => document.getElementById(id);
const els = {
  modelProgress: $("model-progress"),
  modelProgressBar: $("model-progress-bar"),
  modelStatus: $("model-status"),
  modelError: $("model-error"),
  statusBadge: $("status-badge"),
  statusDot: $("status-dot"),
  statusTitle: $("status-title"),
  statusProgressWrap: $("status-progress-wrap"),
  statusProgressBar: $("status-progress-bar"),
  statusDetail: $("status-detail"),
  statusError: $("status-error"),
  stats: $("stats"),
  statTokens: $("stat-tokens"),
  statDuration: $("stat-duration"),
  statDecode: $("stat-decode"),
  statInfer: $("stat-infer"),
  statRtf: $("stat-rtf"),
  recordBtn: $("record-btn"),
  recordLabel: $("record-label"),
  clearBtn: $("clear-btn"),
  dropZone: $("drop-zone"),
  fileInput: $("file-input"),
  pickFileBtn: $("pick-file-btn"),
  fileName: $("file-name"),
  transcriptInput: $("transcript-input"),
  previewEmpty: $("preview-empty"),
  previewBody: $("preview-body"),
  audioMeta: $("audio-meta"),
  audio: $("audio-player"),
  subtitleToggle: $("subtitle-toggle"),
  subtitleOverlay: $("subtitle-overlay"),
  resultEmpty: $("result-empty"),
  resultBody: $("result-body"),
  alignmentSummary: $("alignment-summary"),
  viewContent: $("view-content"),
  tabs: Array.from(document.querySelectorAll(".tab")),
  searchInput: $("search-input"),
  searchCount: $("search-count"),
  searchPrev: $("search-prev"),
  searchNext: $("search-next"),
  copyBtn: $("copy-btn"),
  downloadTs: $("download-ts"),
  downloadPlain: $("download-plain"),
  downloadAligned: $("download-aligned"),
  downloadJson: $("download-json"),
  clearResultsBtn: $("clear-results-btn"),
  logEmpty: $("log-empty"),
  logList: $("log-list"),
  localeButtons: Array.from(document.querySelectorAll("[data-set-locale]")),
};

const state = {
  modelReady: false,
  modelError: null,
  busy: false,
  recognizing: false,
  recording: false,
  recordStart: 0,
  recordSeconds: 0,
  recordTimer: null,
  mediaRecorder: null,
  mediaStream: null,
  chunks: [],
  lastRecordSec: 0,
  audioUrl: null,
  audioName: "",
  audioSource: "",
  audioSize: 0,
  pcm: null,
  duration: 0,
  decodeMs: 0,
  result: null,
  tokens: [],
  stats: null,
  view: "table",
  search: "",
  hits: [],
  hitIndex: -1,
  activeIndex: -1,
  segmentIndex: null,
  segmentEnd: null,
  playbackRaf: 0,
  reqCounter: 0,
  currentReq: 0,
  locale: detectInitialLocale(),
  logEntries: [],
  transcript: "",
  transcriptChars: [],
  alignment: null,
  alignmentLoading: false,
  alignmentError: null,
  alignSeq: 0,
};
let pinyinDictPromise = null;
function t(key, params) {
  return translate(state.locale, key, params);
}

function detectInitialLocale() {
  try {
    const saved = localStorage.getItem("pinyin-asr-locale");
    if (saved === "zh" || saved === "en") return saved;
  } catch { /* ignore */ }
  const nav = (typeof navigator !== "undefined" && navigator.language ? navigator.language : "zh").toLowerCase();
  return nav.startsWith("zh") ? "zh" : "en";
}

const worker = new Worker(new URL("./worker.js?v=20261222c", import.meta.url), { type: "module" });

/* ---------- utilities ---------- */
function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}
function nowStamp() {
  const d = new Date();
  return d.toLocaleTimeString(state.locale === "en" ? "en-GB" : "zh-CN", { hour12: false });
}
function appendLogLine(entry) {
  const text = entry.raw ?? t(entry.key, entry.params);
  els.logEmpty.hidden = true;
  els.logList.hidden = false;
  const p = document.createElement("p");
  p.textContent = `[${entry.stamp}] ${text}`;
  els.logList.appendChild(p);
}
function appendLogEntry(entry) {
  state.logEntries.push(entry);
  while (state.logEntries.length > 200) state.logEntries.shift();
  appendLogLine(entry);
  while (els.logList.childElementCount > 200) els.logList.removeChild(els.logList.firstElementChild);
  els.logList.scrollTop = els.logList.scrollHeight;
}
function log(key, params) {
  appendLogEntry({ stamp: nowStamp(), key, params });
}
function logRaw(message) {
  appendLogEntry({ stamp: nowStamp(), raw: message });
}
function renderLogs() {
  els.logList.textContent = "";
  if (state.logEntries.length === 0) {
    els.logList.hidden = true;
    els.logEmpty.hidden = false;
    return;
  }
  els.logEmpty.hidden = true;
  els.logList.hidden = false;
  for (const entry of state.logEntries) appendLogLine(entry);
  els.logList.scrollTop = els.logList.scrollHeight;
}
function formatClock(sec) {
  const total = Math.max(0, Math.round(Number(sec) * 100) / 100);
  const m = Math.floor(total / 60);
  const s = total - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
}
function formatDuration(sec) {
  return `${Number(sec).toFixed(2)} s`;
}
function formatMB(bytes) {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}
function formatKB(bytes) {
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}
function safeBaseName() {
  const base = (state.audioName || "pinyin").replace(/\.[^.]+$/, "").replace(/[^\w\u4e00-\u9fff-]+/g, "_");
  return base || "pinyin";
}
function highlightText(text) {
  const q = state.search;
  const esc = escapeHtml(text);
  if (!q) return esc;
  const lower = text.toLowerCase();
  const idx = lower.indexOf(q);
  if (idx < 0) return esc;
  return `${escapeHtml(text.slice(0, idx))}<mark>${escapeHtml(text.slice(idx, idx + q.length))}</mark>${escapeHtml(text.slice(idx + q.length))}`;
}
function highlightChar(ch) {
  const q = state.search;
  const esc = escapeHtml(ch);
  if (!q) return esc;
  const lower = String(ch).toLowerCase();
  const idx = lower.indexOf(q);
  if (idx < 0) return esc;
  return `${escapeHtml(ch.slice(0, idx))}<mark>${escapeHtml(ch.slice(idx, idx + q.length))}</mark>${escapeHtml(ch.slice(idx + q.length))}`;
}
function loadPinyinDict() {
  if (!pinyinDictPromise) pinyinDictPromise = import("./pinyin_dict.js").then((m) => m.PINYIN_DICT);
  return pinyinDictPromise;
}
function alignmentForToken(i) {
  return state.alignment && state.alignment.byToken ? state.alignment.byToken[i] || null : null;
}
function downloadBlob(name, blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function applyStaticI18n() {
  document.documentElement.lang = state.locale === "zh" ? "zh-CN" : "en";
  document.title = t("meta.title");
  const meta = document.querySelector('meta[name="description"]');
  if (meta) meta.setAttribute("content", t("meta.description"));
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    el.setAttribute("placeholder", t(el.dataset.i18nPlaceholder));
  });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => {
    el.setAttribute("title", t(el.dataset.i18nTitle));
  });
  document.querySelectorAll("[data-i18n-aria-label]").forEach((el) => {
    el.setAttribute("aria-label", t(el.dataset.i18nAriaLabel));
  });
  document.querySelectorAll("[data-i18n-content]").forEach((el) => {
    el.setAttribute("content", t(el.dataset.i18nContent));
  });
  for (const btn of els.localeButtons) {
    btn.setAttribute("aria-pressed", btn.dataset.setLocale === state.locale ? "true" : "false");
  }
}

function refreshStatusText() {
  if (state.modelError && !state.modelReady) {
    els.modelProgress.hidden = true;
    els.modelError.hidden = false;
    els.modelError.textContent = t("model.error.prefix", { message: state.modelError });
    setModelStatus(t("model.status.loadFailed"));
    setStatus("error", t("model.error.title"), "", { error: state.modelError });
    return;
  }
  if (state.modelReady) {
    els.modelProgress.hidden = true;
    els.modelError.hidden = true;
    setModelStatus(t("model.status.ready"), "ready");
  }
  if (state.recording) {
    setStatus("recording", t("status.recording.title"), t("status.recording.detail"));
    return;
  }
  if (state.busy) {
    if (state.recognizing) {
      setStatus("busy", t("status.recognizing.title"), t("status.recognizing.detail"), { indeterminate: true });
    } else {
      setStatus("busy", t("status.decoding.title"), t("status.decoding.detail", {
        name: state.audioName || "audio",
        size: state.audioSize ? formatKB(state.audioSize) : "–",
      }));
    }
    return;
  }
  if (state.result) {
    els.modelProgress.hidden = true;
    els.modelError.hidden = true;
    setModelStatus(t("model.status.ready"), "ready");
    if (!state.tokens.length) setStatus("done", t("status.noTokens.title"), t("status.noTokens.detail"));
    else setStatus("done", t("status.done.title"), t("status.done.detail", { n: state.tokens.length }));
    return;
  }
  if (state.modelReady) {
    els.modelProgress.hidden = true;
    els.modelError.hidden = true;
    setModelStatus(t("model.status.ready"), "ready");
    setStatus("ready", t("status.ready.title"), t("status.ready.detail"));
    return;
  }
  setModelStatus(t("model.status.loading"));
  setStatus("loading", t("status.loading.title"), t("status.loading.detail"), { progress: 0 });
}

function refreshLocaleUI() {
  applyStaticI18n();
  updateControls();
  updateRecordButton();
  renderLogs();
  refreshStatusText();
  if (state.tokens.length) {
    renderResult();
    updateSubtitle();
  } else if (state.result) {
    els.resultEmpty.textContent = t("result.noTokens");
  } else {
    els.resultEmpty.textContent = t("result.empty");
  }
  if (!els.subtitleOverlay.classList.contains("empty")) updateSubtitle();
}

function setLocale(next, persist = true) {
  state.locale = normalizeLocale(next);
  if (persist) {
    try { localStorage.setItem("pinyin-asr-locale", state.locale); } catch { /* ignore */ }
  }
  worker.postMessage({ type: "setLocale", locale: state.locale });
  refreshLocaleUI();
}

/* ---------- status UI ---------- */
function setModelStatus(text, cls = "") {
  els.modelStatus.textContent = text;
  els.modelStatus.className = "model-status" + (cls ? " " + cls : "");
}
function setStatus(kind, title, detail = "", extra = {}) {
  const map = {
    loading: ["status.badge.loading", "busy"],
    ready: ["status.badge.ready", "ready"],
    recording: ["status.badge.recording", "recording"],
    busy: ["status.badge.busy", "busy"],
    done: ["status.badge.done", "ready"],
    error: ["status.badge.error", "error"],
  };
  const [badgeKey, dotCls] = map[kind] || map.busy;
  els.statusBadge.textContent = t(badgeKey);
  els.statusBadge.className = "status-badge " + (kind === "loading" ? "busy" : kind === "recording" ? "busy" : kind === "busy" ? "busy" : kind === "error" ? "error" : kind === "ready" || kind === "done" ? "ready" : "");
  els.statusDot.className = "dot " + dotCls;
  els.statusTitle.textContent = title;
  if (detail) {
    els.statusDetail.hidden = false;
    els.statusDetail.textContent = detail;
  } else {
    els.statusDetail.hidden = true;
    els.statusDetail.textContent = "";
  }
  if (extra.error) {
    els.statusError.hidden = false;
    els.statusError.textContent = extra.error;
  } else {
    els.statusError.hidden = true;
    els.statusError.textContent = "";
  }
  if (extra.progress !== undefined) {
    els.statusProgressWrap.hidden = false;
    els.statusProgressBar.style.width = `${Math.max(0, Math.min(100, extra.progress))}%`;
  } else if (extra.indeterminate) {
    els.statusProgressWrap.hidden = false;
    els.statusProgressBar.style.width = "100%";
    els.statusProgressBar.style.opacity = "0.45";
  } else {
    els.statusProgressWrap.hidden = true;
    els.statusProgressBar.style.opacity = "";
  }
}

/* ---------- model/worker ---------- */
worker.addEventListener("message", (ev) => {
  const msg = ev.data || {};
  if (msg.type === "workerStarted") {
    log("log.workerStarted");
  } else if (msg.type === "log") {
    if (msg.key) appendLogEntry({ stamp: nowStamp(), key: msg.key, params: msg.params });
    else logRaw(msg.message || "");
  } else if (msg.type === "progress") {
    const { stage, loaded, total, message } = msg;
    let pct = 0;
    if (total > 0) pct = Math.min(100, (loaded / total) * 100);
    else if (stage === "load") pct = 0;
    els.modelProgress.hidden = false;
    els.modelProgressBar.style.width = `${pct}%`;
    setModelStatus(message || t("model.status.loading"));
    if (!state.modelReady) {
      setStatus("loading", t("status.loading.title"), message || t("status.loading.detail"), {
        progress: stage === "load" ? 0 : pct,
      });
    }
  } else if (msg.type === "ready") {
    state.modelReady = true;
    state.modelError = null;
    els.modelProgressBar.style.width = "100%";
    els.modelProgress.hidden = true;
    els.modelError.hidden = true;
    setModelStatus(t("model.status.ready"), "ready");
    const loadSec = msg.loadMs ? msg.loadMs / 1000 : 0;
    log("log.modelReady", { size: formatMB(msg.size || 0), sec: loadSec.toFixed(2) });
    setStatus("ready", t("status.ready.title"), t("status.ready.detail"));
    els.stats.hidden = true;
    updateControls();
  } else if (msg.type === "loadError") {
    state.modelError = msg.message || t("model.error.fallback");
    state.modelReady = false;
    els.modelProgress.hidden = true;
    els.modelError.hidden = false;
    els.modelError.textContent = t("model.error.prefix", { message: state.modelError });
    setModelStatus(t("model.status.loadFailed"), "");
    setStatus("error", t("model.error.title"), "", { error: state.modelError });
    log("log.modelLoadFailed", { message: state.modelError });
    updateControls();
  } else if (msg.type === "result") {
    if (msg.id !== state.currentReq) return;
    handleResult(msg);
  } else if (msg.type === "error") {
    if (msg.id !== undefined && msg.id !== state.currentReq) return;
    handleRecognitionError(msg.message || t("log.recognitionFailedFallback"));
  }
});
worker.addEventListener("error", (ev) => {
  const message = ev.message || t("log.workerErrorFallback");
  log("log.workerError", { message });
  if (!state.modelReady) {
    state.modelError = message;
    els.modelProgress.hidden = true;
    els.modelError.hidden = false;
    els.modelError.textContent = t("model.error.prefix", { message });
    setModelStatus(t("model.status.loadFailed"), "");
    setStatus("error", t("model.error.title"), "", { error: message });
  } else {
    handleRecognitionError(message);
  }
});

worker.postMessage({ type: "init", locale: state.locale });

/* ---------- controls ---------- */
function updateRecordButton() {
  const icon = els.recordBtn.querySelector(".btn-icon");
  if (state.recording) {
    els.recordBtn.classList.add("recording");
    if (icon) icon.innerHTML = '<svg viewBox="0 0 24 24" width="17" height="17" fill="currentColor" stroke="none"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
    els.recordLabel.textContent = t("input.stopLabel", { s: Math.floor(state.recordSeconds) });
  } else {
    els.recordBtn.classList.remove("recording");
    if (icon) icon.innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>';
    els.recordLabel.textContent = t("input.record");
  }
}
function updateControls() {
  const canRecord = state.modelReady && !state.busy;
  els.recordBtn.disabled = state.recording ? false : !canRecord;
  els.clearBtn.disabled = state.busy || state.recording;
  els.dropZone.classList.toggle("disabled", state.busy || state.recording || !state.modelReady);
  els.fileInput.disabled = state.busy || state.recording || !state.modelReady;
  const hasResult = state.tokens.length > 0;
  els.searchInput.disabled = !hasResult;
  els.copyBtn.disabled = !hasResult;
  els.downloadTs.disabled = !hasResult;
  els.downloadPlain.disabled = !hasResult;
  const hasAlignment = !!(state.alignment && state.tokens.length > 0);
  els.downloadAligned.hidden = !hasAlignment;
  els.downloadAligned.disabled = !hasAlignment;
  els.downloadJson.disabled = !hasResult;
  els.clearResultsBtn.disabled = !hasResult && !state.result;
  updateRecordButton();
}

function clearRecordTimer() {
  if (state.recordTimer) {
    clearInterval(state.recordTimer);
    state.recordTimer = null;
  }
}

/* ---------- recording ---------- */
async function startRecording() {
  if (!state.modelReady || state.busy || state.recording) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    const preferred = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/mp4",
      "audio/ogg;codecs=opus",
    ].find((mime) => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported?.(mime));
    const rec = preferred ? new MediaRecorder(stream, { mimeType: preferred, audioBitsPerSecond: 128000 }) : new MediaRecorder(stream);
    state.mediaStream = stream;
    state.mediaRecorder = rec;
    state.chunks = [];
    state.lastRecordSec = 0;
    rec.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) state.chunks.push(e.data);
    };
    rec.onerror = (e) => {
      log("log.recordError", { message: e?.error?.message || e?.error?.name || t("log.unknownError") });
    };
    rec.onstop = async () => {
      clearRecordTimer();
      if (state.mediaStream) {
        for (const track of state.mediaStream.getTracks()) track.stop();
      }
      state.mediaStream = null;
      state.mediaRecorder = null;
      const mime = rec.mimeType || preferred || "audio/webm";
      const blob = new Blob(state.chunks, { type: mime });
      state.chunks = [];
      const elapsed = state.lastRecordSec || 0;
      log("log.recordComplete", { size: formatKB(blob.size), elapsed: elapsed.toFixed(1) });
      if (blob.size === 0) {
        state.busy = false;
        setStatus("error", t("status.recordFailed.title"), t("status.recordFailed.detail"));
        updateControls();
        return;
      }
      try {
        await processAudio(blob, `recording_${Date.now()}.webm`, "recording", true);
      } catch (e) {
        // processAudio reports its own errors; this is a safety net.
        handleRecognitionError(e instanceof Error ? e.message : String(e));
      }
    };
    rec.start(250);
    state.recording = true;
    state.recordStart = performance.now();
    state.recordSeconds = 0;
    log("log.recordStart");
    setStatus("recording", t("status.recording.title"), t("status.recording.detail"));
    els.stats.hidden = true;
    updateControls();
    state.recordTimer = setInterval(() => {
      if (!state.recording) return;
      state.recordSeconds = (performance.now() - state.recordStart) / 1000;
      updateRecordButton();
      if (state.recordSeconds >= MAX_DURATION_SECONDS) {
        log("log.recordLimit", { n: MAX_DURATION_SECONDS });
        stopRecording(true);
      }
    }, 200);
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    log("log.micError", { message });
    setStatus("error", t("status.micError.title"), "", { error: t("status.micError.prefix", { message }) });
  }
}

function stopRecording(autoStop = false) {
  if (!state.recording) return;
  const rec = state.mediaRecorder;
  const elapsed = (performance.now() - state.recordStart) / 1000;
  state.lastRecordSec = elapsed;
  state.recordSeconds = Math.floor(elapsed);
  state.recording = false;
  state.busy = true;
  clearRecordTimer();
  updateControls();
  setStatus("busy", autoStop ? t("status.processing.autoTitle") : t("status.processing.title"), t("status.processing.detail"));
  log("log.recordStop", { sec: elapsed.toFixed(1) });
  if (rec && rec.state !== "inactive") {
    try { rec.stop(); } catch { /* ignore */ }
  } else {
    state.busy = false;
    updateControls();
  }
}

/* ---------- audio decode ---------- */
async function decodeAudioTo16kMono(arrayBuffer) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ac = new AudioCtx();
  let decoded;
  try {
    decoded = await ac.decodeAudioData(arrayBuffer.slice(0));
  } finally {
    try { await ac.close(); } catch { /* ignore */ }
  }
  if (!decoded || decoded.length === 0) throw new Error(t("error.audioEmpty"));
  const duration = decoded.duration;
  if (!Number.isFinite(duration) || duration <= 0) throw new Error(t("error.audioInvalidDuration"));
  const targetLen = Math.max(1, Math.round(duration * SAMPLE_RATE));
  const off = new OfflineAudioContext(1, targetLen, SAMPLE_RATE);
  const source = off.createBufferSource();
  source.buffer = decoded;
  source.connect(off.destination);
  source.start(0);
  const rendered = await off.startRendering();
  const pcm = new Float32Array(rendered.length);
  pcm.set(rendered.getChannelData(0));
  return { pcm, duration: rendered.duration };
}

async function processAudio(blob, name, source, busyAlready = false) {
  if (!busyAlready) {
    if (state.busy || state.recording) return;
    state.busy = true;
    updateControls();
  }
  state.audioName = name || "audio";
  state.audioSource = source;
  state.audioSize = blob.size;
  els.fileName.hidden = false;
  els.fileName.textContent = `${state.audioName} · ${formatKB(blob.size)}`;
  state.result = null;
  state.tokens = [];
  state.stats = null;
  state.search = "";
  state.hits = [];
  state.hitIndex = -1;
  state.activeIndex = -1;
  state.segmentIndex = null;
  state.segmentEnd = null;
  state.alignment = null;
  state.alignmentLoading = false;
  state.alignmentError = null;
  state.transcriptChars = [];
  state.alignSeq++;
  stopPlaybackRaf();
  els.searchInput.value = "";
  els.searchCount.textContent = "";
  els.resultEmpty.hidden = false;
  els.resultEmpty.textContent = t("result.decoding");
  els.resultBody.hidden = true;
  els.stats.hidden = true;
  setStatus("busy", t("status.decoding.title"), t("status.decoding.detail", { name: state.audioName, size: formatKB(blob.size) }));
  try {
    const ab = await blob.arrayBuffer();
    const tDecode0 = performance.now();
    const { pcm, duration } = await decodeAudioTo16kMono(ab);
    const decodeMs = performance.now() - tDecode0;
    state.pcm = pcm;
    state.duration = duration;
    state.decodeMs = decodeMs;
    if (duration > MAX_DURATION_SECONDS + 0.05) {
      throw new Error(t("error.durationTooLong", { duration: duration.toFixed(1), max: MAX_DURATION_SECONDS }));
    }
    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    state.audioUrl = URL.createObjectURL(blob);
    els.audio.src = state.audioUrl;
    els.audio.load();
    els.previewEmpty.hidden = true;
    els.previewBody.hidden = false;
    els.audioMeta.textContent = `${state.audioName} · ${formatClock(duration)} · ${formatKB(blob.size)} · 16 kHz mono`;
    els.subtitleOverlay.textContent = t("preview.waiting");
    els.subtitleOverlay.classList.add("empty");
    els.subtitleOverlay.hidden = !els.subtitleToggle.checked;
    log("log.audioDecoded", { duration: duration.toFixed(2), samples: pcm.length, sec: (decodeMs / 1000).toFixed(3) });

    state.busy = true;
    state.recognizing = true;
    const reqId = ++state.reqCounter;
    state.currentReq = reqId;
    setStatus("busy", t("status.recognizing.title"), t("status.recognizing.detail"), { indeterminate: true });
    log("log.recognizeStart", { samples: pcm.length });
    updateControls();
    worker.postMessage({ type: "recognize", id: reqId, pcm });
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    log("log.audioProcessFailed", { message });
    state.busy = false;
    state.recognizing = false;
    setStatus("error", t("status.audioFailed.title"), "", { error: message });
    els.resultEmpty.textContent = t("result.audioDecodeFailed");
    updateControls();
  }
}

/* ---------- recognition result ---------- */
function handleRecognitionError(message) {
  state.busy = false;
  state.recognizing = false;
  setStatus("error", t("status.recognizingFailed.title"), "", { error: message });
  log("log.recognizeFailed", { message });
  updateControls();
}

function handleResult(msg) {
  state.busy = false;
  state.recognizing = false;
  const tokens = Array.isArray(msg.tokens) ? msg.tokens : [];
  state.tokens = tokens;
  state.result = {
    tokens,
    duration: msg.duration,
    numFrames: msg.numFrames,
    frameSeconds: msg.frameSeconds || FRAME_SECONDS,
    inferMs: msg.inferMs,
    decodeMs: state.decodeMs,
    timingMethod: msg.timingMethod || "audio-energy-v1",
    audioName: state.audioName,
  };
  state.activeIndex = -1;
  state.hitIndex = -1;
  state.hits = [];
  state.search = "";
  state.alignment = null;
  state.alignmentLoading = false;
  state.alignmentError = null;
  state.transcriptChars = extractHanzi(state.transcript);
  els.searchInput.value = "";
  state.stats = {
    duration: msg.duration,
    decodeMs: state.decodeMs,
    inferMs: msg.inferMs,
    rtf: msg.duration > 0 ? (state.decodeMs + msg.inferMs) / 1000 / msg.duration : 0,
    numFrames: msg.numFrames,
  };
  els.statTokens.textContent = String(tokens.length);
  els.statDuration.textContent = formatDuration(msg.duration);
  els.statDecode.textContent = `${(state.decodeMs / 1000).toFixed(3)} s`;
  els.statInfer.textContent = `${(msg.inferMs / 1000).toFixed(3)} s`;
  els.statRtf.textContent = state.stats.rtf.toFixed(3);
  els.stats.hidden = false;

  log("log.recognizeComplete", {
    tokens: tokens.length,
    duration: msg.duration.toFixed(2),
    frames: msg.numFrames,
    decode: (state.decodeMs / 1000).toFixed(3),
    infer: (msg.inferMs / 1000).toFixed(3),
    rtf: state.stats.rtf.toFixed(3),
  });
  if (tokens.length > 0) log("log.timingRefined");

  if (tokens.length === 0) {
    setStatus("done", t("status.noTokens.title"), t("status.noTokens.detail"));
    els.resultEmpty.hidden = false;
    els.resultEmpty.textContent = t("result.noTokens");
    els.resultBody.hidden = true;
    updateSearchControls();
    updateControls();
    return;
  }
  setStatus("done", t("status.done.title"), t("status.done.detail", { n: tokens.length }));
  els.resultEmpty.hidden = true;
  els.resultBody.hidden = false;
  renderResult();
  if (els.transcriptInput.value.trim()) void applyTranscript();
  updateControls();
}

/* ---------- result rendering ---------- */
function updateSearchControls() {
  const n = state.hits.length;
  els.searchCount.textContent = n > 0 ? `${state.hitIndex >= 0 ? state.hitIndex + 1 : "–"}/${n}` : "";
  els.searchPrev.disabled = n === 0;
  els.searchNext.disabled = n === 0;
}
function computeHits() {
  const q = state.search;
  state.hits = [];
  if (q) {
    state.tokens.forEach((tok, i) => {
      const meta = alignmentForToken(i);
      const hay = `${tok.text} ${meta?.char || ""}`.toLowerCase();
      if (hay.includes(q)) state.hits.push(i);
    });
  }
  if (state.hitIndex >= state.hits.length) state.hitIndex = state.hits.length ? state.hits.length - 1 : -1;
}
function renderAlignmentSummary() {
  const el = els.alignmentSummary;
  const text = (state.transcript || "").trim();
  if (!text || !state.tokens.length) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  if (state.alignmentLoading) {
    el.hidden = false;
    el.className = "alignment-summary loading";
    el.textContent = t("alignment.loading");
    return;
  }
  if (state.alignmentError) {
    el.hidden = false;
    el.className = "alignment-summary warn";
    el.textContent = t("alignment.failed", { message: state.alignmentError });
    return;
  }
  if (!state.transcriptChars || state.transcriptChars.length === 0) {
    el.hidden = false;
    el.className = "alignment-summary warn";
    el.textContent = t("alignment.noHanzi");
    return;
  }
  const a = state.alignment;
  if (!a) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.hidden = false;
  if (a.matched === a.totalChars && a.mismatches === 0 && a.unmatchedTokens === 0) {
    el.className = "alignment-summary";
    el.textContent = t("alignment.allMatched", { n: a.totalChars });
    return;
  }
  const parts = [t("alignment.summaryBase", { chars: a.totalChars, tokens: a.totalTokens, matched: a.matched })];
  if (a.mismatches > 0) {
    const diffs = [];
    a.byToken.forEach((m, i) => {
      if (m && !m.isMatch) {
        const expected = m.expected || m.readings.join("/") || "?";
        diffs.push(t("alignment.diffItem", { char: m.char, expected, actual: state.tokens[i].text }));
      }
    });
    parts.push(t("alignment.mismatches", {
      n: a.mismatches,
      list: diffs.slice(0, 3).join(t("alignment.listSep")) + (diffs.length > 3 ? t("alignment.etc") : ""),
    }));
  }
  if (a.unmatchedChars.length > 0) {
    const s = a.unmatchedChars.join("");
    parts.push(t("alignment.unmatchedChars", { chars: s.length > 16 ? s.slice(0, 16) + "…" : s }));
  }
  if (a.unmatchedTokens > 0) parts.push(t("alignment.unmatchedTokens", { n: a.unmatchedTokens }));
  el.className = "alignment-summary warn";
  el.textContent = parts.join("；");
}
function tokenWordHtml(tok, i) {
  const meta = alignmentForToken(i);
  if (meta && meta.char) {
    const readings = meta.readings.length ? meta.readings.join("/") : t("alignment.dictMissing");
    const title = meta.isMatch
      ? t("alignment.titleMatch", { char: meta.char, readings })
      : t("alignment.titleDiff", { readings, pinyin: tok.text });
    return `<span class="word-pair"><span class="hanzi${meta.isMatch ? "" : " mismatch"}" title="${escapeHtml(title)}">${highlightChar(meta.char)}</span><span class="pinyin">${highlightText(tok.text)}</span></span>`;
  }
  return `<span class="pinyin">${highlightText(tok.text)}</span>`;
}
function renderResult() {
  const tokens = state.tokens;
  if (!tokens.length) {
    els.resultBody.hidden = true;
    els.alignmentSummary.hidden = true;
    if (state.result) {
      els.resultEmpty.hidden = false;
      els.resultEmpty.textContent = t("result.noTokens");
    }
    updateSearchControls();
    return;
  }
  els.resultEmpty.hidden = true;
  els.resultBody.hidden = false;
  computeHits();
  renderAlignmentSummary();
  const hitSet = new Set(state.hits);
  const hasChars = !!(state.alignment && state.alignment.byToken && state.alignment.byToken.some((m) => m && m.char));
  if (state.view === "table") {
    const head = `
      <div class="table-head">
        <span class="col-word">${hasChars ? t("result.tableWordBoth") : t("result.tableWord")}</span>
        <span class="col-time">${t("result.tableTime")}</span>
        <span class="col-audio">${t("result.tableAudio")}</span>
      </div>`;
    const rows = tokens.map((tok, i) => {
      const playing = state.segmentIndex === i;
      const conf = typeof tok.confidence === "number" ? ` · ${Math.round(tok.confidence * 100)}%` : "";
      const meta = alignmentForToken(i);
      const label = meta && meta.char ? `${meta.char} ${tok.text}` : tok.text;
      return `
        <div class="table-row${hitSet.has(i) ? " hit" : ""}" data-token-index="${i}" title="${escapeHtml(t("table.playTitle", { label }))}">
          <span class="col-word">${tokenWordHtml(tok, i)}</span>
          <span class="col-time">[${formatClock(tok.start)} → ${formatClock(tok.end)}]<span class="confidence">${conf}</span></span>
          <span class="col-audio">
            <button type="button" class="row-play-btn${playing ? " playing" : ""}" data-action="play" data-index="${i}" title="${playing ? t("table.stop") : t("table.play")}" aria-label="${escapeHtml(playing ? t("table.stopAria", { text: tok.text }) : t("table.playAria", { text: tok.text }))}">${playing ? "■" : "▶"}</button>
            <button type="button" class="row-save-btn" data-action="save" data-index="${i}" title="${t("table.downloadTitle")}" aria-label="${escapeHtml(t("table.downloadAria", { text: tok.text }))}">⤓</button>
          </span>
        </div>`;
    }).join("");
    els.viewContent.innerHTML = `<div class="table-wrap">${head}${rows}</div>`;
  } else if (state.view === "timestamped") {
    const lines = tokens.map((tok, i) => {
      const meta = alignmentForToken(i);
      const ch = meta && meta.char ? `${highlightChar(meta.char)} ` : "";
      return `[${formatClock(tok.start)} -> ${formatClock(tok.end)}] ${ch}${highlightText(tok.text)}`;
    });
    els.viewContent.innerHTML = `<pre class="timestamped-pre">${lines.join("\n")}</pre>`;
  } else {
    const spans = tokens.map((tok, i) => {
      const meta = alignmentForToken(i);
      const inner = meta && meta.char
        ? `<span class="pinyin-pair"><span class="plain-hanzi">${highlightChar(meta.char)}</span><span class="plain-pinyin">${highlightText(tok.text)}</span></span>`
        : highlightText(tok.text);
      return `<span class="plain-token${hitSet.has(i) ? " hit" : ""}" data-token-index="${i}">${inner}</span>`;
    }).join(" ");
    els.viewContent.innerHTML = `<div class="plain-text">${spans}</div>`;
  }
  updateSearchControls();
  updateActiveClasses();
  updatePlayButtons();
}

function updateActiveClasses() {
  const idx = state.activeIndex;
  document.querySelectorAll("#view-content [data-token-index]").forEach((el) => {
    if (el.classList.contains("table-row") || el.classList.contains("plain-token")) {
      el.classList.toggle("active", Number(el.dataset.tokenIndex) === idx);
    }
  });
}
function updatePlayButtons() {
  document.querySelectorAll("#view-content .row-play-btn").forEach((btn) => {
    const idx = Number(btn.dataset.index);
    const playing = state.segmentIndex === idx;
    btn.classList.toggle("playing", playing);
    btn.textContent = playing ? "■" : "▶";
    btn.title = playing ? t("table.stop") : t("table.play");
    btn.setAttribute("aria-label", playing ? t("table.stopAria", { text: state.tokens[idx]?.text || "" }) : t("table.playAria", { text: state.tokens[idx]?.text || "" }));
  });
}
function updateActiveToken(idx, forceSubtitle = false) {
  if (state.activeIndex === idx && !forceSubtitle) return;
  state.activeIndex = idx;
  updateActiveClasses();
  updateSubtitle();
}
function updateSubtitle() {
  if (!els.subtitleToggle.checked) {
    els.subtitleOverlay.hidden = true;
    return;
  }
  els.subtitleOverlay.hidden = false;
  const tok = state.activeIndex >= 0 ? state.tokens[state.activeIndex] : null;
  if (tok) {
    const meta = alignmentForToken(state.activeIndex);
    els.subtitleOverlay.textContent = meta && meta.char ? `${meta.char} · ${tok.text}` : tok.text;
    els.subtitleOverlay.classList.remove("empty");
  } else if (els.audio && !els.audio.paused) {
    els.subtitleOverlay.textContent = "…";
    els.subtitleOverlay.classList.add("empty");
  } else {
    els.subtitleOverlay.textContent = t("preview.waiting");
    els.subtitleOverlay.classList.add("empty");
  }
}

function findTokenAt(time) {
  const tokens = state.tokens;
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (time >= tok.start && time < tok.end) return i;
  }
  return -1;
}
function stopPlaybackRaf() {
  if (state.playbackRaf) {
    cancelAnimationFrame(state.playbackRaf);
    state.playbackRaf = 0;
  }
}
function playbackTick() {
  const audio = els.audio;
  if (!audio || audio.paused || audio.ended) {
    stopPlaybackRaf();
    updateSubtitle();
    return;
  }
  if (state.segmentIndex !== null && state.segmentEnd !== null && audio.currentTime >= state.segmentEnd - 0.004) {
    const ended = state.segmentIndex;
    state.segmentIndex = null;
    state.segmentEnd = null;
    updatePlayButtons();
    audio.pause();
    try { audio.currentTime = state.tokens[ended] ? state.tokens[ended].end : audio.currentTime; } catch { /* ignore */ }
    updateActiveToken(state.tokens[ended] ? ended : -1);
    return;
  }
  const idx = findTokenAt(audio.currentTime);
  updateActiveToken(idx);
  state.playbackRaf = requestAnimationFrame(playbackTick);
}
function ensurePlaybackLoop() {
  if (!state.playbackRaf) state.playbackRaf = requestAnimationFrame(playbackTick);
}
function playFromToken(idx) {
  const tok = state.tokens[idx];
  if (!tok || !state.audioUrl) return;
  state.segmentIndex = null;
  state.segmentEnd = null;
  updatePlayButtons();
  try {
    els.audio.currentTime = tok.start;
    const p = els.audio.play();
    if (p && p.catch) p.catch((e) => log("log.playFailed", { message: e.message || e }));
  } catch (e) {
    log("log.playFailed", { message: e instanceof Error ? e.message : e });
  }
}
function toggleSegment(idx) {
  const tok = state.tokens[idx];
  if (!tok || !state.audioUrl) return;
  if (state.segmentIndex === idx && !els.audio.paused) {
    state.segmentIndex = null;
    state.segmentEnd = null;
    updatePlayButtons();
    els.audio.pause();
    updateActiveToken(findTokenAt(els.audio.currentTime));
    return;
  }
  state.segmentIndex = idx;
  state.segmentEnd = tok.end;
  updatePlayButtons();
  try {
    els.audio.currentTime = tok.start;
    const p = els.audio.play();
    if (p && p.catch) p.catch((e) => log("log.playFailed", { message: e.message || e }));
    ensurePlaybackLoop();
  } catch (e) {
    log("log.playFailed", { message: e instanceof Error ? e.message : e });
  }
}

els.audio.addEventListener("play", () => { updateSubtitle(); ensurePlaybackLoop(); });
els.audio.addEventListener("timeupdate", () => {
  if (state.segmentIndex !== null && state.segmentEnd !== null && els.audio.currentTime >= state.segmentEnd - 0.004) {
    const ended = state.segmentIndex;
    state.segmentIndex = null;
    state.segmentEnd = null;
    updatePlayButtons();
    els.audio.pause();
    try { els.audio.currentTime = state.tokens[ended] ? state.tokens[ended].end : els.audio.currentTime; } catch { /* ignore */ }
    updateActiveToken(ended);
    return;
  }
  updateActiveToken(findTokenAt(els.audio.currentTime));
});
els.audio.addEventListener("seeked", () => updateActiveToken(findTokenAt(els.audio.currentTime), true));
els.audio.addEventListener("pause", () => {
  stopPlaybackRaf();
  if (state.segmentIndex !== null) {
    state.segmentIndex = null;
    state.segmentEnd = null;
    updatePlayButtons();
  }
  updateActiveToken(findTokenAt(els.audio.currentTime), true);
});
els.audio.addEventListener("ended", () => {
  stopPlaybackRaf();
  state.segmentIndex = null;
  state.segmentEnd = null;
  updatePlayButtons();
  updateActiveToken(-1, true);
});

/* ---------- result actions ---------- */
els.viewContent.addEventListener("click", (ev) => {
  const target = ev.target;
  if (!(target instanceof Element)) return;
  const actionBtn = target.closest("[data-action]");
  if (actionBtn) {
    const idx = Number(actionBtn.dataset.index);
    const action = actionBtn.dataset.action;
    if (action === "play") toggleSegment(idx);
    else if (action === "save") downloadTokenWav(idx);
    return;
  }
  const row = target.closest("[data-token-index]");
  if (row) {
    const idx = Number(row.dataset.tokenIndex);
    playFromToken(idx);
  }
});

function encodeWavBlob(samples, sampleRate = SAMPLE_RATE) {
  const len = samples.length;
  const buffer = new ArrayBuffer(44 + len * 2);
  const view = new DataView(buffer);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + len * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, len * 2, true);
  for (let i = 0; i < len; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}
function downloadTokenWav(idx) {
  const tok = state.tokens[idx];
  if (!tok || !state.pcm) return;
  const startSample = Math.max(0, Math.floor(tok.start * SAMPLE_RATE));
  const endSample = Math.min(state.pcm.length, Math.ceil(tok.end * SAMPLE_RATE));
  if (endSample <= startSample) { log("log.tokenEmpty", { text: tok.text }); return; }
  const slice = state.pcm.slice(startSample, endSample);
  const blob = encodeWavBlob(slice, SAMPLE_RATE);
  const name = `${safeBaseName()}_${idx + 1}_${tok.text}.wav`;
  downloadBlob(name, blob);
  log("log.tokenExported", { index: idx + 1, name, size: formatKB(blob.size) });
}

async function applyTranscript() {
  const seq = ++state.alignSeq;
  const text = els.transcriptInput.value;
  state.transcript = text;
  const chars = extractHanzi(text);
  state.transcriptChars = chars;
  state.alignmentError = null;
  if (!state.tokens.length || chars.length === 0) {
    state.alignment = null;
    state.alignmentLoading = false;
    if (state.tokens.length) {
      renderResult();
      updateSubtitle();
    }
    updateControls();
    return;
  }
  state.alignment = null;
  state.alignmentLoading = true;
  if (state.tokens.length) renderResult();
  try {
    const dict = await loadPinyinDict();
    if (seq !== state.alignSeq) return;
    state.alignment = alignTranscript(chars, state.tokens.map((t) => t.text), dict);
    state.alignmentLoading = false;
    log("log.alignSummary", {
      chars: chars.length,
      tokens: state.tokens.length,
      exact: state.alignment.exact,
      mismatches: state.alignment.mismatches,
      unmatched: state.alignment.unmatchedChars.length,
    });
    renderResult();
    updateSubtitle();
    updateControls();
  } catch (e) {
    if (seq !== state.alignSeq) return;
    state.alignmentLoading = false;
    state.alignmentError = e instanceof Error ? e.message : String(e);
    log("log.alignFailed", { message: state.alignmentError });
    renderResult();
    updateSubtitle();
    updateControls();
  }
}
function timestampText() {
  return state.tokens.map((t, i) => {
    const meta = alignmentForToken(i);
    const ch = meta && meta.char ? `${meta.char} ` : "";
    return `[${formatClock(t.start)} -> ${formatClock(t.end)}] ${ch}${t.text}`;
  }).join("\n") + "\n";
}
function plainText() {
  return state.tokens.map((t) => t.text).join(" ") + "\n";
}
function alignedText() {
  const lines = state.tokens.map((t, i) => {
    const meta = alignmentForToken(i);
    const ch = meta && meta.char ? meta.char : "-";
    const status = meta ? (meta.isMatch ? "match" : "diff") : "unmatched";
    return `${ch}\t${t.text}\t${t.start.toFixed(2)}\t${t.end.toFixed(2)}\t${status}`;
  });
  return t("aligned.header") + "\n" + lines.join("\n") + "\n";
}
function exportJsonText() {
  const a = state.alignment;
  const alignment = a ? {
    transcript: state.transcript.trim(),
    total_chars: a.totalChars,
    total_tokens: a.totalTokens,
    matched_chars: a.matched,
    exact_matches: a.exact,
    pronunciation_mismatches: a.mismatches,
    unmatched_chars: a.unmatchedChars,
    unmatched_tokens: a.unmatchedTokens,
    by_token: a.byToken.map((m) => m ? {
      char: m.char,
      readings: m.readings,
      matches_pinyin: m.isMatch,
    } : null),
  } : null;
  const payload = {
    model: "pinyinASR model_int8_dq.onnx (INT8 per-channel DQ MatMul/Conv)",
    audio: state.audioName,
    audio_duration: state.duration,
    frame_seconds: FRAME_SECONDS,
    timing_method: state.result?.timingMethod || "audio-energy-v1",
    transcript: state.transcript.trim() || null,
    alignment,
    decode_ms: Math.round(state.decodeMs),
    infer_ms: Math.round(state.result?.inferMs || 0),
    tokens: state.tokens.map((t, i) => {
      const m = alignmentForToken(i);
      return {
        index: i + 1,
        pinyin: t.text,
        hanzi: m ? m.char : null,
        hanzi_readings: m ? m.readings : [],
        hanzi_matches_pinyin: m ? m.isMatch : null,
        start: Number(t.start.toFixed(3)),
        end: Number(t.end.toFixed(3)),
        peak_start: Number((t.peakStart ?? t.start).toFixed(3)),
        peak_end: Number((t.peakEnd ?? t.end).toFixed(3)),
        confidence: Number((t.confidence ?? 0).toFixed(4)),
      };
    }),
  };
  return JSON.stringify(payload, null, 2) + "\n";
}
els.downloadTs.addEventListener("click", () => {
  if (!state.tokens.length) return;
  downloadBlob(`${safeBaseName()}_pinyin_timestamped.txt`, new Blob([timestampText()], { type: "text/plain;charset=utf-8" }));
  log("log.exportTs", { n: state.tokens.length });
});
els.downloadPlain.addEventListener("click", () => {
  if (!state.tokens.length) return;
  downloadBlob(`${safeBaseName()}_pinyin.txt`, new Blob([plainText()], { type: "text/plain;charset=utf-8" }));
  log("log.exportPlain", { n: state.tokens.length });
});
els.downloadAligned.addEventListener("click", () => {
  if (!state.alignment || !state.tokens.length) return;
  downloadBlob(`${safeBaseName()}_pinyin_aligned.txt`, new Blob([alignedText()], { type: "text/plain;charset=utf-8" }));
  log("log.exportAligned", { n: state.tokens.length });
});
els.downloadJson.addEventListener("click", () => {
  if (!state.tokens.length) return;
  downloadBlob(`${safeBaseName()}_pinyin.json`, new Blob([exportJsonText()], { type: "application/json;charset=utf-8" }));
  log("log.exportJson");
});
els.copyBtn.addEventListener("click", async () => {
  if (!state.tokens.length) return;
  const text = timestampText();
  try {
    await navigator.clipboard.writeText(text);
    els.copyBtn.textContent = t("result.copied");
    log("log.copied");
    setTimeout(() => { els.copyBtn.textContent = t("result.copy"); }, 1500);
  } catch (e) {
    log("log.copyFailed", { message: e instanceof Error ? e.message : e });
  }
});

/* ---------- tabs/search ---------- */
for (const tab of els.tabs) {
  tab.addEventListener("click", () => {
    state.view = tab.dataset.view || "table";
    for (const t of els.tabs) {
      const active = t === tab;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", active ? "true" : "false");
    }
    if (state.tokens.length) renderResult();
  });
}
els.searchInput.addEventListener("input", () => {
  state.search = els.searchInput.value.trim().toLowerCase();
  state.hitIndex = -1;
  computeHits();
  renderResult();
});
function moveHit(delta) {
  if (!state.hits.length) return;
  if (state.hitIndex < 0) state.hitIndex = delta > 0 ? 0 : state.hits.length - 1;
  else state.hitIndex = (state.hitIndex + delta + state.hits.length) % state.hits.length;
  updateSearchControls();
  const tokenIdx = state.hits[state.hitIndex];
  const row = document.querySelector(`#view-content [data-token-index="${tokenIdx}"]`);
  if (row) row.scrollIntoView({ block: "nearest", behavior: "smooth" });
}
els.searchPrev.addEventListener("click", () => moveHit(-1));
els.searchNext.addEventListener("click", () => moveHit(1));

/* ---------- preview controls / optional transcript ---------- */
els.subtitleToggle.addEventListener("change", () => {
  updateSubtitle();
});
els.transcriptInput.addEventListener("input", () => {
  void applyTranscript();
});

/* ---------- input controls ---------- */
els.recordBtn.addEventListener("click", () => {
  if (state.recording) stopRecording(false);
  else startRecording();
});

els.pickFileBtn.addEventListener("click", (ev) => {
  ev.stopPropagation();
  if (state.busy || state.recording || !state.modelReady) return;
  els.fileInput.click();
});
els.dropZone.addEventListener("click", (ev) => {
  if (state.busy || state.recording || !state.modelReady) return;
  if (ev.target instanceof Element && ev.target.closest("button")) return;
  els.fileInput.click();
});
els.dropZone.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" || ev.key === " ") {
    ev.preventDefault();
    if (!state.busy && !state.recording && state.modelReady) els.fileInput.click();
  }
});
els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files && els.fileInput.files[0];
  els.fileInput.value = "";
  if (file) void handleFile(file);
});
els.dropZone.addEventListener("dragover", (ev) => {
  ev.preventDefault();
  if (!state.busy && !state.recording && state.modelReady) els.dropZone.classList.add("drag");
});
els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("drag"));
els.dropZone.addEventListener("drop", (ev) => {
  ev.preventDefault();
  els.dropZone.classList.remove("drag");
  if (state.busy || state.recording || !state.modelReady) return;
  const file = ev.dataTransfer?.files?.[0];
  if (file) void handleFile(file);
});

async function handleFile(file) {
  if (state.busy || state.recording || !state.modelReady) return;
  log("log.fileSelected", { name: file.name, size: formatKB(file.size) });
  els.fileName.hidden = false;
  els.fileName.textContent = `${file.name} · ${formatKB(file.size)}`;
  try {
    await processAudio(file, file.name, "file");
  } catch (e) {
    handleRecognitionError(e instanceof Error ? e.message : String(e));
  }
}

els.clearBtn.addEventListener("click", () => {
  if (state.busy || state.recording) return;
  clearAll();
});
els.clearResultsBtn.addEventListener("click", () => {
  if (state.busy || state.recording) return;
  clearResults();
});

function cancelPlayback() {
  stopPlaybackRaf();
  state.segmentIndex = null;
  state.segmentEnd = null;
  try { els.audio.pause(); } catch { /* ignore */ }
}
function clearResults() {
  cancelPlayback();
  state.result = null;
  state.tokens = [];
  state.stats = null;
  state.search = "";
  state.hits = [];
  state.hitIndex = -1;
  state.activeIndex = -1;
  state.alignSeq++;
  state.alignment = null;
  state.alignmentLoading = false;
  state.alignmentError = null;
  state.transcriptChars = extractHanzi(state.transcript);
  els.alignmentSummary.hidden = true;
  els.searchInput.value = "";
  els.searchCount.textContent = "";
  els.resultEmpty.hidden = false;
  els.resultEmpty.textContent = t("result.empty");
  els.resultBody.hidden = true;
  els.viewContent.innerHTML = "";
  els.stats.hidden = true;
  setStatus(state.modelReady ? "ready" : "loading", state.modelReady ? t("status.ready.title") : t("status.loading.title"), state.modelReady ? t("result.clearDoneDetail") : "");
  updateControls();
  log("log.resultsCleared");
}
function clearAll() {
  cancelPlayback();
  if (state.audioUrl) {
    URL.revokeObjectURL(state.audioUrl);
    state.audioUrl = null;
  }
  els.audio.removeAttribute("src");
  els.audio.load();
  state.pcm = null;
  state.duration = 0;
  state.audioName = "";
  state.audioSource = "";
  state.audioSize = 0;
  state.result = null;
  state.tokens = [];
  state.stats = null;
  state.search = "";
  state.hits = [];
  state.hitIndex = -1;
  state.activeIndex = -1;
  state.alignSeq++;
  state.transcript = "";
  state.transcriptChars = [];
  state.alignment = null;
  state.alignmentLoading = false;
  state.alignmentError = null;
  if (els.transcriptInput) els.transcriptInput.value = "";
  if (els.alignmentSummary) els.alignmentSummary.hidden = true;
  els.fileName.hidden = true;
  els.fileName.textContent = "";
  els.previewEmpty.hidden = false;
  els.previewBody.hidden = true;
  els.subtitleOverlay.textContent = t("preview.waiting");
  els.subtitleOverlay.classList.add("empty");
  els.resultEmpty.hidden = false;
  els.resultEmpty.textContent = t("result.empty");
  els.resultBody.hidden = true;
  els.viewContent.innerHTML = "";
  els.searchInput.value = "";
  els.searchCount.textContent = "";
  els.stats.hidden = true;
  setStatus(state.modelReady ? "ready" : "loading", state.modelReady ? t("status.ready.title") : t("status.loading.title"), state.modelReady ? t("result.clearAllDetail") : "");
  updateControls();
  log("log.allCleared");
}

// Initial UI state
applyStaticI18n();
for (const btn of els.localeButtons) {
  btn.addEventListener("click", () => setLocale(btn.dataset.setLocale));
}
setStatus("loading", t("status.loading.title"), t("status.loading.detail"), { progress: 0 });
updateControls();
log("log.pageLoaded");
