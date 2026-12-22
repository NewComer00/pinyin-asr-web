# Third-party notices and attribution

This project is released under the MIT License (`LICENSE`). It uses the following
third-party software, models, dictionaries and benchmarking resources under their
own licenses:

| Component | Source | License | Usage / notes |
|---|---|---|---|
| PinyinASR model (`model_fp16_dynb.onnx`, original 189.76 MB) | [Xiantaidu/PinyinASR](https://github.com/Xiantaidu/PinyinASR) v1.0.0 | Apache-2.0 | Upstream SingingHuBERT CTC pinyin model; training/export code was lost upstream. License/NOTICE copies in `licenses/PinyinASR-LICENSE.txt` and `licenses/PinyinASR-NOTICE.txt`. |
| PinyinASR INT8 quantized ONNX (`model_int8_dq.onnx`, 97.94 MB) | [NewComer00/PinyinASR-quant](https://huggingface.co/NewComer00/PinyinASR-quant) | Apache-2.0 | Derived by offline weight quantization (per-channel INT8 `DequantizeLinear` for MatMul + Conv; FP32 heads); fetched at runtime from Hugging Face (with `hf-mirror.com` fallback) and SHA-256 verified. Weights are **not** bundled in this repository. |
| `pinyin-data` v0.16.2 | [mozillazg/pinyin-data](https://github.com/mozillazg/pinyin-data) | MIT | Source for `pinyin_dict.js` (toneless Hanzi→pinyin readings restricted to the PinyinASR vocabulary); license in `licenses/pinyin-data-LICENSE.txt`. |
| ONNX Runtime Web 1.31.1 (WASM runtime `ort/`) | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT | Browser inference runtime; license in `licenses/ONNXRuntime-MIT.txt`. |
| Model vocabulary/config | from PinyinASR v1.0.0 bundle | Apache-2.0 | `model/pinyin_vocab.json`, `model/pinyin_to_phone.txt`, `model/config.json`. |

## Benchmark / model card

The quantized model's reproducible benchmark (THCHS-30-test-mini-12 + SNR-5 dB noisy subset-6,
MIR-1K-mini-4, local Chinese singing pair) and the FP16 baseline comparison are documented in
[`NewComer00/PinyinASR-quant`](https://huggingface.co/NewComer00/PinyinASR-quant):

- THCHS-30 test subset: `FluidInference/THCHS-30-tests` (test split of THCHS-30, Apache-2.0), original corpus from OpenSLR 18; audio not redistributed.
- MIR-1K-mini-4: MIRLAB MIR-1K (`http://mirlab.org/dataset/public/MIR-1K.zip`); audio not redistributed.
- Reference pinyin for the benchmark generated with `pypinyin` 0.56.0 (MIT).

The web app itself does not redistribute any benchmark audio or song audio; users record or
upload their own local audio in the browser.
