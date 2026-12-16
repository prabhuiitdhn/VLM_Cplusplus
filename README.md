# Staff_VLM - C++ inference lab (SmolVLM-256M)

Pure C++17, no Python at run time. One file per way of running the model, shared code in modules.

## 1. Model files

The files below (fp32 / int8 / q4 ONNX graphs, `model.safetensors`, tokenizer and configs for SmolVLM-256M-Instruct) are already
in `models/SmolVLM-256M-Instruct/` and stored with **Git LFS** (~2 GB). Install Git LFS (`git lfs install`) before cloning.
The fp16 / q4f16 / bnb4 / uint8 / quantized ONNX variants are not in the repo (unsupported by the loader or duplicates).
The code never downloads anything; to use another copy, pass `--model-dir`.

Source of the files (Hugging Face `HuggingFaceTB/SmolVLM-256M-Instruct`, *Files* tab) and what each is needed for:

| File | Needed for |
|---|---|
| `config.json`, `preprocessor_config.json`, `processor_config.json`, `tokenizer.json` | everything (tokenizer, image size, KV shapes) |
| `onnx/vision_encoder.onnx`, `onnx/embed_tokens.onnx`, `onnx/decoder_model_merged.onnx` | 01, 02, 09 (fp32 baseline) |
| `onnx/*_int8.onnx`, `onnx/*_q4.onnx` (all three graphs each) | 01 `--variant _int8` / `_q4` |
| `model.safetensors` (~0.5 GB) | 06, 07, 08 (real weights); they fall back to synthetic data without it |
| `generation_config.json`, `special_tokens_map.json`, `added_tokens.json`, `vocab.json`, `merges.txt` | optional |

If the `onnx/` folder is not in that repo, it is in `onnx-community/SmolVLM-256M-Instruct`. The fp16/q4f16 variants are not
supported by the loader (they need fp16 I/O); use fp32, `_int8`, `_q4`.

For llama.cpp (file 03): `ggml-org/SmolVLM-256M-Instruct-GGUF` -> `SmolVLM-256M-Instruct-Q8_0.gguf` and `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`
into `models/SmolVLM-256M-Instruct-GGUF/`.

## 2. Build

```
powershell -ExecutionPolicy Bypass -File setup_third_party.ps1   # once: downloads ONNX Runtime 1.23.2 (CPU) into third_party/
build.bat                      # MSVC + Ninja -> build\bin\*.exe   (override compiler script with set VCVARS=...)
.\build\bin\test_core.exe      # self-tests, no model files needed
```
`third_party/` ships `stb_image*.h` and `httplib.h`; the ONNX Runtime SDK is downloaded by the setup script (it is not in git).
To use the GPU: put the `onnxruntime-win-x64-gpu` SDK in `third_party/onnxruntime` and pass `--cuda`.
The setup script also removes four `constexpr` keywords from `onnxruntime_cxx_api.h`, because VS2017's compiler cannot build
them (a newer MSVC does not need this).

## 3. The files (run in this order)

| # | File | What it teaches | Status here |
|---|---|---|---|
| 01 | `inference_c++_01_onnxruntime.cpp` | the full VLM: preprocess -> vision encoder -> embedding merge -> prefill -> KV-cache decode loop; `--variant _int8/_q4` | built; logic verified on a tiny fake model; needs the real files for real text |
| 02 | `inference_c++_02_tensorrt.cpp` | TensorRT engine build (fp32/fp16/int8 calibration), enqueueV3, ORT-vs-TRT latency + cosine check | written, **not compiled** (needs TensorRT SDK + CUDA toolkit) |
| 03 | `inference_c++_03_llamacpp.cpp` | llama.cpp + libmtmd, GGUF quantization, quantized K/V cache | written, **not compiled** (needs your llama.cpp build) |
| 04 | `inference_c++_04_vllm_client.cpp` | vLLM as a service: streaming HTTP client, TTFT/stream rate | built; tested against `mock_openai_server` |
| 05 | `inference_c++_05_trtllm_client.cpp` | TensorRT-LLM as a service (needs Ampere+, not your T1200) | built; same client as 04 |
| 06 | `inference_c++_06_quant_int8.cpp` | per-tensor vs per-channel, W8A8 int32 GEMV, SmoothQuant | built and run |
| 07 | `inference_c++_07_quant_fp8.cpp` | E4M3/E5M2 numerics, FP8 vs INT8 on outliers | built and run |
| 08 | `inference_c++_08_quant_int4_awq_gptq.cpp` | RTN vs AWQ vs GPTQ, GPTQ/AWQ packed layouts, W4A16 GEMV | built and run |
| 09 | `inference_c++_09_kv_cache.cpp` | KV size math, GQA, paged allocator + prefix sharing, quantized KV on real generation | built and run (part C needs the ONNX files) |

Modules: `src/core` (json, BPE tokenizer, image, prompt, config, metrics, args), `src/engine` (ORT vision encoder, decoder with
KV-cache, pipeline, `IVisionEncoder` interface that TensorRT plugs into), `src/quant` (safetensors, int8, fp8, int4, kvcache),
`src/client` (OpenAI-style streaming client).

## 4. Hardware reality (T1200, Turing sm_75, 4 GB)

* TensorRT FP32/FP16/INT8: yes. **FP8: no** (Ada/Hopper). **TensorRT-LLM: no** (needs sm_80+; Linux). vLLM: only Linux/WSL2.
* So files 04/05 are clients; start the servers on a Linux/WSL2/cloud GPU and point `--host/--port` at them.
* `mock_openai_server.exe` imitates such a server for testing the clients.

## 5. First run checklist

All commands are run from the repo root in PowerShell (note the leading `.\`). `--model-dir` defaults to
`models\SmolVLM-256M-Instruct`; point it at wherever you downloaded the model:

```
$M = "D:\innovation\Staff_VLM\SmolVLM-256M-Instruct"
.\build\bin\inference_cpp_01_onnxruntime.exe --model-dir $M --show-prompt
.\build\bin\inference_cpp_01_onnxruntime.exe --model-dir $M --image your.jpg
.\build\bin\inference_cpp_01_onnxruntime.exe --model-dir $M --variant _int8
```

1. `--show-prompt` - check the prompt has 64 `<image>` tokens and the decoded tail
   ends with `<fake_token_around_image>...<end_of_utterance>\nAssistant:`.
2. Run it with `--image your.jpg`; compare the text with the HF/transformers output once (greedy decoding should match).
3. `--variant _int8`, `--variant _q4`: compare TTFT, tok/s, peak RSS and text.
4. Then 06 -> 07 -> 08 -> 09 (`.\build\bin\inference_cpp_06_quant_int8.exe --model-dir $M`, ...).

Known approximations: the tokenizer treats every non-ASCII code point as a letter (exact for ASCII prompts); the image resize
mirrors PIL Lanczos but is not bit-identical to it.
