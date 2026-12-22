// PinyinASR ONNX inference worker (ONNX Runtime Web, WASM backend).
import * as ort from "./ort/ort.mjs";
import { refineTokenBoundaries } from "./refine.js?v=20261222c";
import { translate, normalizeLocale } from "./i18n.js?v=20261222c";

const FRAME_SECONDS = 320 / 16000; // 7-layer HuBERT CNN stride = 320 samples @ 16 kHz = 20 ms
const SAMPLE_RATE = 16000;
const MAX_DURATION_SECONDS = 60;
const SPECIAL_TOKENS = new Set(["<blank>", "<pad>", "<unk>", "pad"]);
const MODEL_SIZE = 97937293;
const MODEL_SHA256 = "7854d0a3272fcaa1e7ee8a3cfb02bfe9e0cbcedec205ca75dffe7b76c011d432";
const MODEL_CACHE_NAME = "pinyin-asr-models-v1";
const MODEL_CACHE_KEY = new URL("./__pinyin_asr_cache__/model_int8_dq.onnx", import.meta.url).href;
const MODEL_IDB_NAME = "pinyin-asr-models-v1";
const MODEL_IDB_STORE = "models";
const MODEL_SOURCES = [
  {
    name: "Hugging Face",
    url: "https://huggingface.co/NewComer00/PinyinASR-quant/resolve/main/models/model_int8_dq.onnx",
  },
  {
    name: "HF Mirror",
    url: "https://hf-mirror.com/NewComer00/PinyinASR-quant/resolve/main/models/model_int8_dq.onnx",
  },
];

let session = null;
let id2token = {};
let blankId = 0;
let initPromise = null;
let locale = "zh";

function t(key, params) {
  return translate(locale, key, params);
}

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

function log(key, params) {
  post("log", { key, params });
}

async function fetchModelWithProgress(url, onProgress) {
  const res = await fetch(url, { redirect: "follow" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const headerTotal = Number(res.headers.get("content-length")) || 0;
  const total = headerTotal > 0 ? headerTotal : MODEL_SIZE;
  let bytes;
  if (res.body && typeof res.body.getReader === "function") {
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    let lastReport = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      if (now - lastReport > 120 || (total > 0 && loaded >= total)) {
        lastReport = now;
        onProgress(loaded, total);
      }
    }
    bytes = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) {
      bytes.set(c, off);
      off += c.byteLength;
    }
    onProgress(loaded, total || loaded);
  } else {
    const ab = await res.arrayBuffer();
    bytes = new Uint8Array(ab);
    onProgress(bytes.byteLength, total || bytes.byteLength);
  }
  return bytes;
}

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function openModelCache() {
  try {
    if (typeof caches !== "undefined") return await caches.open(MODEL_CACHE_NAME);
  } catch { /* Cache API unavailable */ }
  return null;
}

function openModelDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    let req;
    try { req = indexedDB.open(MODEL_IDB_NAME, 1); }
    catch (e) { reject(e); return; }
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(MODEL_IDB_STORE)) db.createObjectStore(MODEL_IDB_STORE);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("IndexedDB open failed"));
    req.onblocked = () => reject(new Error("IndexedDB blocked"));
  });
}

function idbGetModel() {
  return openModelDb().then((db) => new Promise((resolve, reject) => {
    let tx;
    try { tx = db.transaction(MODEL_IDB_STORE, "readonly"); }
    catch (e) { db.close(); reject(e); return; }
    const req = tx.objectStore(MODEL_IDB_STORE).get(MODEL_SHA256);
    req.onsuccess = () => {
      const result = req.result;
      db.close();
      resolve(result && result.bytes ? new Uint8Array(result.bytes) : null);
    };
    req.onerror = () => { db.close(); reject(req.error || new Error("IndexedDB read failed")); };
  }));
}

function idbSetModel(bytes) {
  return openModelDb().then((db) => new Promise((resolve, reject) => {
    let tx;
    try { tx = db.transaction(MODEL_IDB_STORE, "readwrite"); }
    catch (e) { db.close(); reject(e); return; }
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); reject(tx.error || new Error("IndexedDB write failed")); };
    tx.onabort = () => { db.close(); reject(tx.error || new Error("IndexedDB write aborted")); };
    try { tx.objectStore(MODEL_IDB_STORE).put({ sha256: MODEL_SHA256, size: bytes.byteLength, bytes }, MODEL_SHA256); }
    catch (e) { db.close(); reject(e); }
  }));
}

async function verifyCachedBytes(buf) {
  if (buf.byteLength !== MODEL_SIZE) return { ok: false, reason: "size" };
  const digest = await sha256Hex(buf);
  if (digest !== MODEL_SHA256) return { ok: false, reason: "sha" };
  return { ok: true };
}

async function readModelCache(cache) {
  // 1) Cache Storage (preferred)
  if (cache) {
    try {
      const hit = await cache.match(MODEL_CACHE_KEY);
      if (hit) {
        post("progress", { stage: "cache", loaded: 0, total: MODEL_SIZE, message: t("worker.progress.cacheRead") });
        const buf = new Uint8Array(await hit.arrayBuffer());
        const verified = await verifyCachedBytes(buf);
        if (verified.ok) {
          log("worker.log.cacheHit", { backend: t("worker.cache.cacheStorage") });
          return { bytes: buf, source: t("worker.source.cache") };
        }
        await cache.delete(MODEL_CACHE_KEY);
        log(verified.reason === "size" ? "worker.log.cacheInvalidSize" : "worker.log.cacheInvalidSha");
      }
    } catch (e) {
      log("worker.log.cacheReadFailed", { message: e instanceof Error ? e.message : String(e) });
    }
  }
  // 2) IndexedDB fallback (if Cache API is unavailable or missed)
  try {
    const buf = await idbGetModel();
    if (buf) {
      post("progress", { stage: "cache", loaded: 0, total: MODEL_SIZE, message: t("worker.progress.cacheRead") });
      const verified = await verifyCachedBytes(buf);
      if (verified.ok) {
        log("worker.log.cacheHit", { backend: t("worker.cache.indexedDB") });
        return { bytes: buf, source: t("worker.source.cache") };
      }
      log(verified.reason === "size" ? "worker.log.cacheInvalidSize" : "worker.log.cacheInvalidSha");
    }
  } catch { /* IndexedDB unavailable or empty */ }
  return null;
}

async function loadModelBytes() {
  const cache = await openModelCache();
  const cached = await readModelCache(cache);
  if (cached) return cached;
  log("worker.log.cacheMiss");
  const errors = [];
  for (const source of MODEL_SOURCES) {
    try {
      log("worker.log.downloadStart", { source: source.name });
      post("progress", {
        stage: "download",
        loaded: 0,
        total: MODEL_SIZE,
        message: t("worker.progress.downloadInitial", { source: source.name }),
      });
      const bytes = await fetchModelWithProgress(source.url, (loaded, total) => {
        post("progress", {
          stage: "download",
          loaded,
          total,
          message: total > 0
            ? t("worker.progress.download", { source: source.name, loaded: (loaded / 1e6).toFixed(1), total: (total / 1e6).toFixed(1) })
            : t("worker.progress.downloadNoTotal", { source: source.name, loaded: (loaded / 1e6).toFixed(1) }),
        });
      });
      if (bytes.byteLength !== MODEL_SIZE) {
        throw new Error(t("worker.error.size", { got: bytes.byteLength, expected: MODEL_SIZE }));
      }
      const digest = await sha256Hex(bytes);
      if (digest !== MODEL_SHA256) {
        throw new Error(t("worker.error.sha", { digest }));
      }
      log("worker.log.downloadOk", { source: source.name, sha: digest.slice(0, 12) });
      let stored = false;
      let storeError = null;
      if (cache) {
        try {
          await cache.put(MODEL_CACHE_KEY, new Response(bytes, {
            headers: { "Content-Type": "application/octet-stream" },
          }));
          stored = true;
          log("worker.log.cacheStored", { backend: t("worker.cache.cacheStorage") });
        } catch (e) { storeError = e; }
      }
      if (!stored) {
        try {
          await idbSetModel(bytes);
          stored = true;
          log("worker.log.cacheStored", { backend: t("worker.cache.indexedDB") });
        } catch (e) { storeError = storeError || e; }
      }
      if (!stored) {
        log("worker.log.cacheStoreFailed", {
          message: storeError instanceof Error ? storeError.message : String(storeError || "storage unavailable"),
        });
      }
      return { bytes, source: source.name };
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      errors.push(`${source.name}: ${message}`);
      log("worker.log.downloadFailed", { source: source.name, message });
    }
  }
  throw new Error(t("worker.error.downloadAll", {
    sources: MODEL_SOURCES.map((s) => s.name).join(" / "),
    errors: errors.join(locale === "zh" ? "；" : "; "),
  }));
}

async function init() {
  if (initPromise) return initPromise;
  initPromise = (async () => {
    const t0 = performance.now();
    const ortBase = new URL("./ort/", import.meta.url).href;
    ort.env.wasm.wasmPaths = {
      mjs: ortBase + "ort-wasm-simd-threaded.mjs",
      wasm: ortBase + "ort-wasm-simd-threaded.wasm",
    };
    const supportsThreads = self.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined";
    const cores = typeof navigator !== "undefined" && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 1;
    ort.env.wasm.numThreads = supportsThreads ? Math.max(1, Math.min(4, cores)) : 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.simd = true;
    log("worker.log.ortInit", {
      version: ort.version ? " " + ort.version : "",
      threads: ort.env.wasm.numThreads,
      coi: supportsThreads ? "" : t("worker.log.ortCoi"),
    });

    // Vocabulary
    const vocabUrl = new URL("./model/pinyin_vocab.json", import.meta.url);
    const vocabRes = await fetch(vocabUrl);
    if (!vocabRes.ok) throw new Error(t("worker.error.vocab", { status: vocabRes.status }));
    const vocabJson = await vocabRes.json();
    id2token = {};
    for (const [token, id] of Object.entries(vocabJson)) id2token[Number(id)] = String(token);
    blankId = Number(vocabJson["<blank>"] ?? 0);
    log("worker.log.vocab", { count: Object.keys(id2token).length, blank: blankId });

    // Model (runtime download from Hugging Face with SHA-256 verification)
    const { bytes, source } = await loadModelBytes();
    post("progress", { stage: "load", loaded: 0, total: 0, message: t("worker.progress.loading") });
    log("worker.log.modelReady", { source, size: (bytes.byteLength / 1e6).toFixed(1) });
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const loadMs = performance.now() - t0;
    post("ready", {
      loadMs,
      size: bytes.byteLength,
      source,
      inputNames: session.inputNames,
      outputNames: session.outputNames,
    });
  })();
  try {
    await initPromise;
  } catch (e) {
    initPromise = null;
    throw e;
  }
}

function recognize(pcm) {
  if (!session) throw new Error(t("worker.error.notReady"));
  if (!(pcm instanceof Float32Array) || pcm.length === 0) throw new Error(t("worker.error.emptyAudio"));
  const n = pcm.length;
  const duration = n / SAMPLE_RATE;
  if (duration > MAX_DURATION_SECONDS + 0.05) {
    throw new Error(t("worker.error.tooLong", { duration: duration.toFixed(1), max: MAX_DURATION_SECONDS }));
  }
  const inputValues = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = pcm[i];
    inputValues[i] = Number.isFinite(v) ? v : 0;
  }
  const feeds = {
    input_values: new ort.Tensor("float32", inputValues, [1, n]),
    attention_mask: new ort.Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]),
  };
  const t0 = performance.now();
  return session.run(feeds).then((outputs) => {
    const inferMs = performance.now() - t0;
    const logits = outputs.logits;
    if (!logits) throw new Error(t("worker.error.noLogits"));
    const dims = logits.dims;
    const T = Number(dims[1]);
    const C = Number(dims[2]);
    const data = logits.data;
    const ids = new Int32Array(T);
    const frameConf = new Float32Array(T);
    for (let f = 0; f < T; f++) {
      const off = f * C;
      let max = -Infinity;
      let arg = 0;
      for (let c = 0; c < C; c++) {
        const v = data[off + c];
        if (v > max) { max = v; arg = c; }
      }
      ids[f] = arg;
      let sum = 0;
      for (let c = 0; c < C; c++) {
        sum += Math.exp(data[off + c] - max);
      }
      frameConf[f] = sum > 0 ? 1 / sum : 0;
    }

    const raw = [];
    let prev = -1;
    let runStart = 0;
    const pushRun = (id, startFrame, endFrame) => {
      const token = id2token[id];
      if (token === undefined) return;
      if (SPECIAL_TOKENS.has(token.toLowerCase())) return;
      if (endFrame <= startFrame) return;
      let conf = 0;
      const count = Math.max(1, endFrame - startFrame);
      for (let f = startFrame; f < endFrame; f++) conf += frameConf[f];
      conf /= count;
      raw.push({
        text: token,
        startFrame,
        endFrame,
        peakStart: startFrame * FRAME_SECONDS,
        peakEnd: Math.min(duration, endFrame * FRAME_SECONDS),
        confidence: conf,
      });
    };
    for (let f = 0; f < T; f++) {
      const id = ids[f];
      if (id !== prev) {
        if (prev !== -1 && prev !== blankId) pushRun(prev, runStart, f);
        if (id !== blankId) runStart = f;
        prev = id;
      }
    }
    if (prev !== -1 && prev !== blankId) pushRun(prev, runStart, T);

    // CTC emits a short spike (usually 1 frame) per syllable. Refine each
    // token's start/end with the 10 ms audio energy envelope (silence gaps,
    // energy valleys, acoustic onset/offset).
    const refined = refineTokenBoundaries(inputValues, raw, duration);
    if (raw.length > 0) {
      log("worker.log.refine", { mode: refined.onsetMode ? "onset" : "peak", thr: refined.activeThresh.toFixed(4) });
    }
    const tokens = raw.map((t, i) => ({
      ...t,
      start: refined.starts[i],
      end: refined.ends[i],
    }));

    return {
      tokens,
      duration,
      numFrames: T,
      frameSeconds: FRAME_SECONDS,
      inferMs,
      timingMethod: "audio-energy-v1",
    };
  });
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  const { id, type } = msg;
  if (msg.locale) locale = normalizeLocale(msg.locale);
  try {
    if (type === "setLocale") {
      return;
    }
    if (type === "init") {
      await init();
    } else if (type === "recognize") {
      if (!session) await init();
      const pcm = msg.pcm instanceof Float32Array ? msg.pcm : new Float32Array(msg.pcm);
      const result = await recognize(pcm);
      post("result", { id, ...result });
    } else if (type === "ping") {
      post("pong", { id });
    }
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    if (type === "init") post("loadError", { id, message });
    else post("error", { id, message });
    log("worker.log.error", { message });
  }
};

post("workerStarted", {});
