# Pinyin ASR Web Demo

[![GitHub Pages](https://img.shields.io/badge/demo-GitHub%20Pages-blue)](https://newcomer00.github.io/pinyin-asr-web/)

A fully client-side Chinese **pinyin ASR** web app: record from the microphone (or drop an
audio file), and get toneless pinyin syllables with start/end timestamps. No backend, no
audio upload, no required text input. Optionally paste the Chinese transcript to align each
original Hanzi character to the recognized pinyin.

The interface supports **中文 / English** (auto-detected from the browser language, with a
language switch in the top-right corner; the choice is persisted in `localStorage`).

**Live demo:** <https://newcomer00.github.io/pinyin-asr-web/>

![Pinyin ASR Web Demo](docs/screenshots/desktop.png)

*English UI: [docs/screenshots/desktop-en.png](docs/screenshots/desktop-en.png)*

## Features

- **Source shortcut & references**: a GitHub icon in the top-left corner opens this repository
  (`https://github.com/NewComer00/pinyin-asr-web`); the hero links to the upstream PinyinASR
  project, quantized model and the sherpa-onnx forced-alignment reference demo.
- **Bilingual UI (中文 / English)**: one-click language switch in the hero; all labels, hints,
  result tables, status messages, transcript alignment summaries, exports and logs update
  immediately in the selected language; defaults to the browser language.
- **Record-only workflow**: microphone recording via `MediaRecorder`; stop -> auto decode,
  resample to 16 kHz mono, run the ONNX model in a Web Worker, and show results. Drag/drop or
  file picker (wav / mp3 / m4a / flac / ogg / webm) is also supported as a fallback.
- **Pinyin + timestamps**: CTC greedy decode over 407 toneless pinyin syllables. Raw CTC
  spikes are refined into plausible syllable boundaries with a 10 ms RMS energy-envelope
  algorithm (`refine.js`): silence gaps, energy-valley transitions, acoustic onset/offset for
  the first/last syllable. Raw peak times stay in the JSON export.
- **Optional Chinese transcript alignment**: paste the original Chinese text (optional) and
  `align.js` aligns Hanzi to recognized pinyin by polyphonic-reading-aware edit-distance DP.
  Results show Hanzi–pinyin pairs (e.g. `轻 qing`), mark pronunciation mismatches (e.g.
  ASR error `敲` with recognized `xiao`), and report unmatched characters/tokens. Dictionary
  from `pinyin-data` (MIT), lazy-loaded.
- **Views & interactions**: table (原文 / 拼音 / time / confidence / actions), timestamped
  text, plain pinyin; click a row to play from that syllable; per-syllable play/stop and WAV
  download; search (pinyin or Hanzi) with match navigation; copy; download timestamped `.txt`,
  pure-pinyin `.txt`, aligned `.txt`, and JSON; preview audio with live current-syllable subtitle.
- **Model management**: downloads the quantized INT8 ONNX model (`97.94 MB`) at runtime from
  [NewComer00/PinyinASR-quant](https://huggingface.co/NewComer00/PinyinASR-quant), verifies
  its exact size and SHA-256 in the browser, falls back to `hf-mirror.com` if needed, and
  shows download progress. Weights are not stored in this repository. After a verified
  download the model is stored in **Cache Storage** (`pinyin-asr-models-v1`) with an
  **IndexedDB** fallback, so page refreshes read + re-verify it locally instead of
  downloading 98 MB again; clearing site data re-downloads it.
- **Privacy**: recording, audio decoding, ONNX inference, and transcript alignment all run
  locally in the browser; no audio or text is sent to any server (only the static model file
  is fetched).

## Quick start (local)

Requires a modern browser (Chromium/Edge, Firefox, Safari with module Worker + WebAssembly
support; microphone needs `localhost` or HTTPS). Model download needs internet access to
Hugging Face or the mirror.

```bash
# Option A: local dev server with COOP/COEP headers -> 4 WASM threads
node serve.mjs            # http://127.0.0.1:8787/

# Option B: plain static server (single-thread WASM, works anywhere)
python3 -m http.server 8787
```

No build step or npm install is required; runtime files are vendored in `ort/`.

## Model & quantization

- **Model**: PinyinASR v1.0.0 (`Xiantaidu/PinyinASR`, Apache-2.0) — SingingHuBERT-style CTC,
  12 layers, hidden 768, 16 kHz mono input, output `logits [1, T, 409]` at 20 ms/frame.
- **Runtime file**: [`models/model_int8_dq.onnx`](https://huggingface.co/NewComer00/PinyinASR-quant/resolve/main/models/model_int8_dq.onnx)
  - **97.94 MB** (49% smaller than upstream FP16 189.76 MB), SHA-256
    `7854d0a3272fcaa1e7ee8a3cfb02bfe9e0cbcedec205ca75dffe7b76c011d432`.
  - Quantization: per-output-channel INT8 `DequantizeLinear` for MatMul and Conv weights,
    FP32 `feature_projection`/`lm_head`; exact aggregate PER/SER vs FP16 on the validation
    suites. See the model card and reproducible benchmark (THCHS-30 test-mini, 5 dB noise
    subset, MIR-1K-mini, local singing) at
    [NewComer00/PinyinASR-quant](https://huggingface.co/NewComer00/PinyinASR-quant).
- Why not edit the model for timestamps? Upstream ships only an inference ONNX bundle (training
  code lost); posteriors are single-frame CTC spikes, so the app adds audio-based boundary
  refinement instead (`refine.js`).
- `pinyin_dict.js` is generated from `mozillazg/pinyin-data` v0.16.2 (MIT), trimmed to toneless
  readings present in the PinyinASR vocabulary and loaded lazily when a transcript is entered.

## How it works

| File | Role |
|---|---|
| `index.html`, `styles.css` | Static UI (responsive light/dark) |
| `app.js` | Recording, WebAudio decode/resample, UI state/views, playback, exports, transcript alignment orchestration |
| `worker.js` | Web Worker: downloads + SHA-256-verifies the model, creates ORT-Web WASM session, runs inference + CTC decode, calls `refine.js` |
| `refine.js` | 10 ms RMS energy-envelope timestamp refinement (gap detection, valley/onset placement, boundaries) |
| `i18n.js` | zh/en message tables + `translate()` used by both the page and Web Worker |
| `align.js` | Hanzi extraction + edit-distance alignment to pinyin (polyphonic readings, mismatches, unmatched counts) |
| `pinyin_dict.js` | Lazy-loaded Hanzi→toneless pinyin readings (`pinyin-data`, MIT) |
| `ort/` | Vendored ONNX Runtime Web 1.31.1 CPU WASM runtime (`ort.mjs`, `ort-wasm-simd-threaded.{mjs,wasm}`) |
| `model/` | Upstream config, vocabulary, syllable→phone map (weights are downloaded from HF) |
| `licenses/` | Apache-2.0 / MIT license texts for third-party components |
| `serve.mjs` | Optional local static server with COOP/COEP for 4-thread WASM |

- **Decode**: 16 kHz mono PCM -> ONNX -> CTC greedy decode (`blank_id=0`, collapse repeats,
  skip specials) -> raw peak frame per syllable (20 ms grid) -> energy refinement.
- **Timestamps**: raw CTC spikes are single frames; `refine.js` analyses RMS in 10 ms frames /
  25 ms windows with 30 ms Gaussian smoothing, adaptive silence threshold, silence-gap
  retention, energy-valley boundary snapping (with legato fallback), and acoustic onset/offset
  for the first/last syllable. JSON retains both refined `start`/`end` and raw
  `peak_start`/`peak_end`.
- **Transcript alignment**: Chinese characters are aligned to recognized pinyin with
  polyphonic reading sets and edit distance (`match=0`, mismatch `<` skipping both); mismatch
  characters get a dotted underline and summary note; unmatched text/tokens are reported.

## Reference

- **Original GitHub project:** <https://github.com/Xiantaidu/PinyinASR>
- **Quantized model:** <https://huggingface.co/NewComer00/PinyinASR-quant>

The UI layout and interaction flow are inspired by the sherpa-onnx forced-alignment web demo:

- **sherpa-onnx Forced Alignment Web Demo (Chinese MFA - biaobei pinyin):**
  <https://k2-fsa.github.io/sherpa/onnx/forced-alignment/demo/zh-biaobei-pinyin>
- Upstream demo source: <https://github.com/k2-fsa/sherpa-onnx/tree/master/react-examples/forced-alignment>

This project differs in backend/model: it runs **PinyinASR** (a toneless pinyin CTC model)
directly on your recording — no transcript is required — and optionally aligns a provided
Chinese transcript to the recognized pinyin. The reference demo is built with sherpa-onnx and
Chinese MFA forced-alignment models.

## Notes / limitations

- GitHub Pages cannot set COOP/COEP headers, so the live GitHub Pages demo runs ORT-Web WASM
  in **single-thread** mode; `serve.mjs` locally enables 4 threads when cross-origin isolated.
  Single-thread ORT-Web inference is roughly 1.1× real time on the test clip; 4-thread local
  runs are ~3–4× faster.
- First load downloads the 97.9 MB model from Hugging Face; progress, size and SHA-256
  verification are shown. It is then cached in browser Cache Storage (IndexedDB fallback),
  so subsequent refreshes load from cache (still SHA-256 verified). A mirror fallback is
  attempted if the primary download fails; clearing site data forces a fresh download.
- Audio per recording/upload is capped at 60 s to keep browser attention memory bounded.
- Recognition uses a toneless pinyin CTC model (no language model); homophones/polyphonic
  ambiguity, noisy audio, and singing vs speech domains can produce errors. CTC timestamps
  are approximate; see the model card benchmark for accuracy details.
- The optional transcript must be in Chinese; non-Han characters are ignored for alignment.
  Polyphonic characters use all readings from `pinyin-data`, choosing the one matching the
  recognized pinyin during alignment.

## License

Project code is MIT (`LICENSE`). PinyinASR model weights / derivatives are Apache-2.0;
`pinyin-data` and ONNX Runtime Web are MIT. See `THIRD_PARTY.md` and `licenses/` for details.
