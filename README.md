# VLM_Cplusplus - run a small Vision-Language Model (SmolVLM-256M) from C++

You give it a picture, it writes a sentence about the picture. Everything runs **on your own PC, in C++, on the CPU** - no Python,
no GPU, no internet needed after setup. The repo also contains small labs that teach quantization (INT8 / FP8 / 4-bit AWQ & GPTQ)
and KV-cache optimisation, plus optional code for TensorRT, llama.cpp, vLLM and TensorRT-LLM.

```
picture --> resize to 512x512 --> vision encoder --> image tokens --+
                                                                    +--> language decoder (KV-cache) --> text
your question --> tokenizer ----------------------------------------+
```

---

## Quick start (Windows 10/11, 64-bit)

Follow the steps in order. Every command is copy-paste. Total time: about 30 minutes (most of it downloading).

### Step 0 - Install the tools (once)

Open **PowerShell** and run these. If a tool is already installed, skip it.

```powershell
winget install --id Git.Git -e
winget install --id Kitware.CMake -e
winget install --id Ninja-build.Ninja -e
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

* **Git** (it includes Git LFS, which downloads the model files).
* **CMake + Ninja**: the build system.
* **Visual Studio Build Tools, workload "Desktop development with C++"**: the C++ compiler (about 6 GB, takes a while).

**Close PowerShell and open a new one** afterwards, so the new tools are found. Check:

```powershell
git --version ; git lfs version ; cmake --version ; ninja --version
```
All four must print a version. You need roughly **6 GB of free disk space** and **4 GB of RAM**.

> Already have Visual Studio 2017 or newer with the C++ workload? Then you do not need to install the Build Tools.

### Step 1 - Download the project (code + model, about 2.4 GB)

```powershell
git lfs install
git clone https://github.com/prabhuiitdhn/VLM_Cplusplus.git
cd VLM_Cplusplus
```

Check that the model really downloaded (it must be a few hundred MB, not a few hundred *bytes*):

```powershell
dir models\SmolVLM-256M-Instruct\onnx\vision_encoder.onnx
```
Expected size: about **374 MB** (`374,xxx,xxx`). If it is tiny (about 130 bytes), run `git lfs pull` and check again.

### Step 2 - Download the ONNX Runtime library (once, about 80 MB)

```powershell
powershell -ExecutionPolicy Bypass -File setup_third_party.ps1
```
This downloads Microsoft's ONNX Runtime into `third_party\onnxruntime`. It prints `Done.` at the end.

### Step 3 - Build

```powershell
.\build.bat
```
It finds Visual Studio by itself and takes 2-5 minutes. At the end you should see `Build finished. Executables are in build\bin`.
If it prints an `ERROR:` line, see the [Troubleshooting](#troubleshooting) table below - the message tells you what to install.

### Step 4 - Check the build (no model needed)

```powershell
.\build\bin\test_core.exe
```
The last line must be `ALL TESTS PASSED`.

### Step 5 - Run your first inference

Always run commands **from the repo folder** (`VLM_Cplusplus`), because the default model path is relative to it.

```powershell
.\build\bin\inference_cpp_01_onnxruntime.exe --image input_images\image_1.jpg
```

You should see timings and the generated sentence, similar to this (numbers depend on your CPU):

```
== onnxruntime CPU variant='' ==
preprocess   :    10.00 ms
vision enc   :   756.47 ms
prefill      :    75.97 ms  (82 prompt tokens)
TTFT         :   842.34 ms
decode       :    33.74 tok/s (35 new tokens)
peak RSS     :  1303.4 MB

TEXT:  In this image we can see a group of people walking on the road. We can also see some vehicles on the road. ...
```

That is it - the model works. Two sample pictures are in `input_images\`.

### Step 6 - Use your own picture and question

```powershell
.\build\bin\inference_cpp_01_onnxruntime.exe --image C:\path\to\photo.jpg --prompt "What colour is the car?" --max-new 64
```
Any size and any common format (jpg, png, bmp...) works; the picture is resized to 512x512 internally. Wide pictures get squeezed
to a square, so for best results use a picture where the interesting part is not tiny.

**Options of `inference_cpp_01_onnxruntime.exe`**

| Option | Meaning | Default |
|---|---|---|
| `--image <file>` | picture to describe (without it, a built-in test drawing is used) | built-in drawing |
| `--prompt "<text>"` | your question or instruction | `Describe this image in one sentence.` |
| `--max-new <n>` | maximum number of words/tokens to generate | 48 |
| `--variant <name>` | smaller/faster model files: `_uint8` or `_q4` (see below) | full precision |
| `--threads <n>` | CPU threads | automatic |
| `--runs <n>` | how many timed repetitions | 3 |
| `--show-prompt` | print the token ids of the prompt (a sanity check) | off |
| `--model-dir <folder>` | use a model stored somewhere else | `models\SmolVLM-256M-Instruct` |
| `--cuda` | use the GPU (needs the GPU build of ONNX Runtime, advanced) | off |

---

## Compare model sizes (quantization)

The repo contains three versions of the model. Try them on the same picture:

```powershell
.\build\bin\inference_cpp_01_onnxruntime.exe --image input_images\image_1.jpg
.\build\bin\inference_cpp_01_onnxruntime.exe --image input_images\image_1.jpg --variant _uint8
.\build\bin\inference_cpp_01_onnxruntime.exe --image input_images\image_1.jpg --variant _q4
```

Measured on one laptop CPU (yours will differ):

| `--variant` | Meaning | Time to first token | Speed | RAM |
|---|---|---|---|---|
| *(none)* | full precision (fp32) | ~0.8 s | ~34 tokens/s | ~1.3 GB |
| `_uint8` | 8-bit weights | ~0.5 s | ~100 tokens/s | ~0.6 GB |
| `_q4` | 4-bit weights | ~0.7 s | ~145 tokens/s | ~0.6 GB |

Smaller models are faster and lighter but may write shorter or less detailed answers - compare the `TEXT:` lines yourself.
The `_int8` files do **not** run on the CPU provider of ONNX Runtime (error `ConvInteger`); use `_uint8` instead.

---

## The other programs

Run from the repo folder. All of them accept `--model-dir` if your model is elsewhere.

| Program | What it teaches | Command |
|---|---|---|
| `inference_cpp_06_quant_int8` | INT8: per-channel scales, W8A8, SmoothQuant, using the real model weights | `.\build\bin\inference_cpp_06_quant_int8.exe` |
| `inference_cpp_07_quant_fp8` | FP8 (E4M3/E5M2) numbers vs INT8, simulated in software | `.\build\bin\inference_cpp_07_quant_fp8.exe` |
| `inference_cpp_08_quant_int4_awq_gptq` | 4-bit: plain rounding vs AWQ vs GPTQ, and how they are packed | `.\build\bin\inference_cpp_08_quant_int4_awq_gptq.exe` |
| `inference_cpp_09_kv_cache` | KV-cache size maths, paged cache, quantized cache on real generation | `.\build\bin\inference_cpp_09_kv_cache.exe --image input_images\image_1.jpg` |
| `inference_cpp_04_vllm_client` / `05_trtllm_client` | talk to a vLLM / TensorRT-LLM server over HTTP | needs a running server, see below |
| `mock_openai_server` | fake server to try 04/05 without a GPU | `.\build\bin\mock_openai_server.exe` then, in a second window, `.\build\bin\inference_cpp_04_vllm_client.exe` |

---

## Where things are

```
models/SmolVLM-256M-Instruct/   model files (tokenizer, configs, ONNX graphs, safetensors) - stored with Git LFS
input_images/                   two sample pictures
src/apps/                       one file per way of running the model (the programs above)
src/core/                       JSON reader, tokenizer, image resize, prompt builder, timers
src/engine/                     the VLM itself: vision encoder, decoder with KV-cache, generate loop
src/quant/                      INT8 / FP8 / INT4 / safetensors / KV-cache code
src/client/                     HTTP client for vLLM / TensorRT-LLM servers
tests/                          self-tests and the mock server
third_party/                    small header-only libraries (ONNX Runtime is downloaded by Step 2)
llamacpp/                       independent sub-project: llama.cpp build + program 03 (own README)
tensorrt/                       independent sub-project: TensorRT program 02 (own README)
build.bat, setup_third_party.ps1, CMakeLists.txt   build scripts of the main project
```

Read the code in this order: `src/apps/inference_c++_01_onnxruntime.cpp` -> `src/engine/vlm_pipeline.cpp` (the generate loop) ->
`src/engine/ort_decoder.cpp` (the KV-cache) -> `src/core/tokenizer.cpp`.

The numbered files in `src/apps/`: **01** ONNX Runtime, **02** TensorRT, **03** llama.cpp, **04** vLLM client, **05** TensorRT-LLM
client, **06** INT8, **07** FP8, **08** 4-bit AWQ/GPTQ, **09** KV-cache.

---

## Advanced / optional (not needed for the quick start)

Each of these is a **separate sub-project with its own README, scripts and build folder**; they never change the main build.

| Program | Sub-project | Status |
|---|---|---|
| **03 llama.cpp** (GGUF, quantized weights and KV-cache, CPU) | [`llamacpp/`](llamacpp/README.md) - portable GCC + llama.cpp, no Visual Studio needed | built and run on the author's PC |
| **02 TensorRT** (NVIDIA GPU: FP16/INT8 vision encoder) | [`tensorrt/`](tensorrt/README.md) - needs the TensorRT and CUDA SDKs (free NVIDIA login) | compiles against TensorRT 10.13 headers; not linked or run |
| **04 / 05 vLLM and TensorRT-LLM clients** | built by the main `build.bat` | clients tested against `mock_openai_server`; real servers run on Linux/WSL2 (vLLM) or Ampere+ GPUs (TensorRT-LLM) |

* **GPU with ONNX Runtime**: replace `third_party\onnxruntime` by the `onnxruntime-win-x64-gpu` SDK, rebuild, add `--cuda`.
* FP8 and TensorRT-LLM need newer NVIDIA GPUs (Ada/Hopper/Ampere); an older card such as Turing/T1200 can run TensorRT FP16/INT8 only.
* The vLLM client talks to `vllm serve HuggingFaceTB/SmolVLM-256M-Instruct`: `.\build\bin\inference_cpp_04_vllm_client.exe --host 127.0.0.1 --port 8000`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `build\bin\...exe : The module 'build' could not be loaded` | In PowerShell start the command with `.\` : `.\build\bin\...` |
| `ERROR: Visual Studio C++ tools not found` | Install the Build Tools (Step 0) and make sure the **Desktop development with C++** workload is ticked. Or set `VCVARS` to your `vcvars64.bat`. |
| `ERROR: cmake not found` / `ninja not found` | Run the matching `winget install` from Step 0, then open a **new** PowerShell. |
| `ERROR: third_party\onnxruntime is missing` | Run Step 2 (`setup_third_party.ps1`). |
| `setup_third_party.ps1 cannot be loaded because running scripts is disabled` | Use the exact command from Step 2 (it contains `-ExecutionPolicy Bypass`). |
| `error: missing model file: ...onnx` | You are not in the repo folder, or the model did not download. `cd` into `VLM_Cplusplus`, or pass `--model-dir`. |
| `vision_encoder.onnx` is only ~130 bytes / `Protobuf parsing failed` | Git LFS files were not downloaded: `git lfs install` then `git lfs pull`. |
| `error: Could not find an implementation for ConvInteger` | You used `--variant _int8`. Use `_uint8` or `_q4`. |
| `cannot read image` | Check the path and that it is a jpg/png/bmp file. |
| Program closes at once / `onnxruntime.dll` not found | Run it from `build\bin` output as shown; `build.bat` copies the DLL next to each program. Rebuild with `.\build.bat`. |
| Build error mentioning `constexpr` in `onnxruntime_cxx_api.h` | You skipped Step 2; the script patches the header for older Visual Studio. Delete `third_party\onnxruntime`, run Step 2 again, rebuild. |
| Out of memory | Use `--variant _q4` (about 0.6 GB RAM). |

---

## Notes

* The default model files are `HuggingFaceTB/SmolVLM-256M-Instruct` (Apache-2.0); ONNX Runtime is MIT.
* The pictures are processed as one 512x512 tile (64 image tokens). The official Python pipeline can also split large pictures into
  several tiles; this C++ version does not, so answers can differ on big, detailed pictures.
* The tokenizer treats every non-ASCII character as a letter (exact for English/ASCII prompts), and the resize follows PIL's Lanczos
  filter without being bit-identical to it.
* The numbers above are CPU timings on one laptop; they are only meant to show the trend.
