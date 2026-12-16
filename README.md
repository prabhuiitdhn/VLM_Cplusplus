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

## All programs at a glance

| # | Program | What it does | Where / how to build | Tested here |
|---|---|---|---|---|
| 01 | `inference_cpp_01_onnxruntime` | the complete VLM (picture -> text) on ONNX Runtime, CPU | main project, `.\build.bat` | yes, on the real model |
| 02 | `inference_cpp_02_tensorrt` | vision encoder on TensorRT (NVIDIA GPU) + decoder on ONNX Runtime | [`tensorrt/`](#part-3---tensorrt-nvidia-gpu-sub-project-tensorrt) | compiles against TensorRT 10.13 headers; not linked or run |
| 03 | `inference_cpp_03_llamacpp` | the same VLM through llama.cpp (GGUF files, CPU) | [`llamacpp/`](#part-2---llamacpp-sub-project-llamacpp) | yes, built and run |
| 04 | `inference_cpp_04_vllm_client` | HTTP client for a vLLM server | main project | yes, against the mock server |
| 05 | `inference_cpp_05_trtllm_client` | HTTP client for a TensorRT-LLM server | main project | yes, against the mock server |
| 06 | `inference_cpp_06_quant_int8` | INT8 quantization lab on the real model weights | main project | yes |
| 07 | `inference_cpp_07_quant_fp8` | FP8 number formats lab | main project | yes |
| 08 | `inference_cpp_08_quant_int4_awq_gptq` | 4-bit quantization lab (RTN vs AWQ vs GPTQ) | main project | yes |
| 09 | `inference_cpp_09_kv_cache` | KV-cache size, paging and quantized-cache lab | main project | yes |
| - | `mock_openai_server`, `test_core` | fake server for 04/05, self-tests | main project | yes |

Programs 01 and 04-09 come from the one command `.\build.bat` (Step 3). Programs 02 and 03 are separate on purpose: they need
different compilers/SDKs and must not be able to break the main build.

---

## Part 1 - Learning labs (programs 06 to 09)

These need no GPU and no extra download. They read the real weights from `models\SmolVLM-256M-Instruct\onnx\model.safetensors`
(if the file is missing they fall back to made-up numbers and say so). Run them from the repo folder. Add `--model-dir <folder>` if your
model lives elsewhere.

**06 - INT8 quantization** `.\build\bin\inference_cpp_06_quant_int8.exe`

Takes one weight matrix (`layers.0.self_attn.q_proj`, 576x576) and compares ways of storing it in 8 bits. Example output:
```
[weights only] relative error   per-tensor: 4.1672%   per-channel: 1.0047%
[W8A8 output]  mean relative error: 1.3427%
[outlier channel x60]  W8A8 error plain: 4.055%   with SmoothQuant(a=0.5): 1.105%
```
Lesson: one scale per output channel is much better than one scale for the whole matrix, and SmoothQuant fixes the damage caused by
a few huge activation values. Option: `--tensor <name part>` picks another weight.

**07 - FP8** `.\build\bin\inference_cpp_07_quant_fp8.exe`

FP8 needs a recent NVIDIA GPU (Ada/Hopper), so this program **simulates FP8 in plain C++** to show the numbers. Example:
```
FP8 E4M3 (per-tensor scale) : 2.6424%      INT8 per-tensor : 3.3677%      INT8 per-channel : 0.9217%
[heavy-tailed copy (rare 40x outliers)]   FP8 E4M3: 2.6698%   INT8 per-tensor: 34.0542%
```
Lesson: INT8 has evenly spaced values (great for well-behaved data); FP8 has log-spaced values, so it survives outliers.

**08 - 4-bit quantization (AWQ and GPTQ)** `.\build\bin\inference_cpp_08_quant_int4_awq_gptq.exe`

Compares plain rounding (RTN), AWQ and GPTQ on the same matrix and prints how the 4-bit values are packed into 32-bit words. Example:
```
method     output MSE       vs RTN   quant time
RTN        179.216830       100.0%         2 ms
AWQ        169.300250        94.5%       461 ms
GPTQ        98.933244        55.2%       276 ms
size: fp16 0.633 MB -> int4 0.171 MB (3.7x smaller)
```
Lower is better. Options: `--group 64` (group size, must divide 576), `--calib 2048` (calibration samples; GPTQ needs far more samples than
columns, otherwise it overfits - the program warns you).

**09 - KV-cache** `.\build\bin\inference_cpp_09_kv_cache.exe --image input_images\image_2.jpg`

Part A prints how big the KV-cache is for different lengths and number formats, part B simulates a *paged* cache (vLLM idea), and part C
re-runs the real model with the cache stored in fewer bits:
```
KV bits          cache MB  first diverge text
8                    0.90           none  In this image we can see a woman walking on the road. ...
4                    0.45           none  (same text)
3                    0.34              3  In this image I can see a woman walking and I can see few cars ...
```
Lesson: 4-bit KV-cache keeps the answer identical here, 3 bits starts to change it. Use `--no-model` to skip part C.

---

## Part 2 - llama.cpp sub-project (`llamacpp/`)

Runs the same model through **llama.cpp** (a popular C++ engine with its own file format, GGUF) from our program 03. It has its own compiler
(a portable GCC downloaded for you), its own build folder and its own scripts, so it cannot affect the main project. Full details:
[`llamacpp/README.md`](llamacpp/README.md). Do these steps from the repo folder, in PowerShell:

1. **Prerequisites:** Git, CMake and Ninja from Step 0 (Visual Studio is *not* needed for this part). About 2 GB of free disk.
2. **Setup (once, about 5 minutes):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File llamacpp\setup_llamacpp.ps1
   ```
   Downloads the GCC compiler (66 MB) and llama.cpp (250 MB) into `third_party\`. It ends with `Setup done`.
3. **Build (10-20 minutes the first time):**
   ```powershell
   .\llamacpp\build_llamacpp.bat
   ```
   It ends with `Build finished:  build-llamacpp\app\bin\inference_cpp_03_llamacpp.exe`.
4. **Create the GGUF model files.** llama.cpp cannot read the ONNX files, so convert the SmolVLM weights that are already in the repo
   (needs any Python with `torch transformers numpy sentencepiece`; `-Python` is the path of that python):
   ```powershell
   powershell -ExecutionPolicy Bypass -File llamacpp\convert_to_gguf.ps1 -Python python
   ```
   This writes four files to `models\SmolVLM-256M-Instruct-GGUF\`: `...-f16.gguf` (313 MB), `...-Q8_0.gguf` (167 MB), `...-Q4_K_M.gguf`
   (119 MB) and `mmproj-...-f16.gguf` (181 MB, the vision part).
   *No Python? Download ready-made files instead* from the Hugging Face page `ggml-org/SmolVLM-256M-Instruct-GGUF` (one `SmolVLM-256M-Instruct-Q8_0.gguf`
   and the matching `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`) into that folder.
5. **Run:**
   ```powershell
   $G = "models\SmolVLM-256M-Instruct-GGUF"
   .\build-llamacpp\app\bin\inference_cpp_03_llamacpp.exe --model $G\SmolVLM-256M-Instruct-Q8_0.gguf --mmproj $G\mmproj-SmolVLM-256M-Instruct-f16.gguf --image input_images\image_2.jpg
   ```
   llama.cpp prints many log lines first; the summary is at the end:
   ```
   prefill      : 13101.48 ms  (877 prompt tokens)
   decode       :    14.00 tok/s (36 new tokens)
   TEXT:  In this image we can see a woman walking on the road. In the background, we can see cars, trees, poles, ...
   ```
6. **Try quantization and a smaller KV-cache:** swap `Q8_0` for `Q4_K_M`, and add `--kv-k q8_0 --kv-v q8_0`.

Options: `--model`, `--mmproj` (required), `--image`, `--prompt`, `--max-new`, `--threads` (default 4), `--kv-k`/`--kv-v` (`f16`, `q8_0`, `q4_0`).
llama.cpp also ships its own demo tool: `build-llamacpp\llama\bin\llama-mtmd-cli.exe`.

**Why is the prefill slower than program 01?** llama.cpp follows the official SmolVLM recipe and cuts a big picture into 12 tiles
(877 tokens); program 01 uses one tile (82 tokens). They are different workloads, not a fair race.

---

## Part 3 - TensorRT (NVIDIA GPU) sub-project (`tensorrt/`)

Runs the vision encoder on **TensorRT** (FP32 / FP16 / INT8) from our program 02 and compares it with ONNX Runtime. Own folder, own build
folder, own scripts. Full details: [`tensorrt/README.md`](tensorrt/README.md).

**Status, honestly:** the code compiles cleanly against the TensorRT 10.13 and CUDA 12.8 headers, but it has *not* been linked or run,
because NVIDIA's libraries need a free login and about 4-5 GB of disk. Expect to fix small things on the first real run.
It needs an NVIDIA GPU; TensorRT 10 supports FP32/FP16/INT8 on GTX 16/RTX 20 series (like the T1200) and newer.

1. **Do Steps 0-3 of the quick start first** (Visual Studio C++, CMake, Ninja, `setup_third_party.ps1`).
2. **Download from NVIDIA (one time):**
   * *CUDA Toolkit 12.x* (12.8 matches driver 573): https://developer.nvidia.com/cuda-downloads - choose a *custom* install with only the runtime and development parts. It sets `CUDA_PATH`.
   * *TensorRT 10.x GA, Windows zip, for CUDA 12.x*: https://developer.nvidia.com/tensorrt (free login). Unzip, e.g. to `C:\TensorRT-10.13.3.9`.
3. **Build:**
   ```powershell
   .\tensorrt\build_tensorrt.bat C:\TensorRT-10.13.3.9 "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
   ```
4. **Run** (the first run builds a TensorRT engine file, one to two minutes; later runs reuse it):
   ```powershell
   .\tensorrt\run_tensorrt.bat C:\TensorRT-10.13.3.9 --image input_images\image_1.jpg --precision fp16
   ```
   You should see `vision encoder  ORT CPU: median ... ms   TensorRT fp16: median ... ms   speed-up ...x`, a cosine-similarity check
   (about 0.9999 for fp16) and then the text.
5. **INT8:** `--precision int8 --calib-dir C:\some\folder\with\50-100\typical\pictures` (calibration pictures decide the accuracy).

---

## Part 4 - vLLM and TensorRT-LLM (programs 04 and 05)

vLLM and TensorRT-LLM are Python/CUDA *server* programs. From C++ you talk to them over HTTP, exactly like a real product would.
They are built by the normal `.\build.bat`.

**Try the clients right now, without any server** (a small fake server answers with a streamed sentence):
```powershell
# window 1
.\build\bin\mock_openai_server.exe
# window 2
.\build\bin\inference_cpp_04_vllm_client.exe --image input_images\image_1.jpg
```
You will see `client TTFT`, the stream rate and the text `A red house under a blue sky.` (the fake answer).

**Use a real server** (Linux, or Windows with WSL2, NVIDIA GPU): `vllm serve HuggingFaceTB/SmolVLM-256M-Instruct --dtype half --max-model-len 4096`,
then `.\build\bin\inference_cpp_04_vllm_client.exe --host 127.0.0.1 --port 8000`. TensorRT-LLM (`trtllm-serve`) needs an Ampere-or-newer
GPU (RTX 30xx and up) on Linux; use `inference_cpp_05_trtllm_client.exe --port 8001`. These two clients have not been tried against the real servers.

**GPU with ONNX Runtime (program 01):** replace `third_party\onnxruntime` by the `onnxruntime-win-x64-gpu` SDK, rebuild, add `--cuda`.
FP8 and TensorRT-LLM need newer GPUs (Ada/Hopper/Ampere); an older card such as Turing/T1200 can run TensorRT FP16/INT8 only.

---

## Where things are

```
models/SmolVLM-256M-Instruct/   model files (tokenizer, configs, ONNX graphs, safetensors) - stored with Git LFS
input_images/                   two sample pictures
docs/                           one study guide per inference type (interview preparation)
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

**One study guide per program** (concepts, where the code is, measured numbers, interview questions and answers): [`docs/`](docs/README.md).
Also there: [interview question bank](docs/INTERVIEW_QUESTIONS.md) (45 staff-level questions), [job-search notes](docs/JOB_SEARCH.md) and
the [block diagrams](docs/blockgram.drawio) (5 pages; open in app.diagrams.net or the VS Code Draw.io extension).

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
| llama.cpp: `ERROR: run first: ...setup_llamacpp.ps1` | Do Part 2 step 2 first (it downloads the GCC compiler and llama.cpp). |
| llama.cpp: `No llama.cpp static libraries found` | The llama.cpp build did not finish; run `.\llamacpp\build_llamacpp.bat` again and read the first error. |
| llama.cpp: `cannot load ...gguf` / `cannot load mmproj` | The GGUF files are missing or the names/paths in the command are wrong (Part 2 step 4). |
| llama.cpp: `ModuleNotFoundError: sentencepiece` (or torch/transformers) while converting | `python -m pip install sentencepiece torch transformers numpy` in the Python you pass with `-Python`. |
| llama.cpp: a newer llama.cpp no longer compiles `inference_c++_03_llamacpp.cpp` | Its C API changed. Use the tested commit: see the end of `llamacpp\README.md`. |
| TensorRT: `TENSORRT_ROOT is not set or has no include/NvInfer.h` | Pass the unzipped TensorRT folder (it contains `include` and `lib`) as the first argument of `build_tensorrt.bat`. |
| TensorRT: `nvinfer_10.dll was not found` | Start the program with `tensorrt\run_tensorrt.bat <TensorRT folder> ...`. |

---

## Notes

* The default model files are `HuggingFaceTB/SmolVLM-256M-Instruct` (Apache-2.0); ONNX Runtime is MIT.
* The pictures are processed as one 512x512 tile (64 image tokens). The official Python pipeline can also split large pictures into
  several tiles; this C++ version does not, so answers can differ on big, detailed pictures.
* The tokenizer treats every non-ASCII character as a letter (exact for English/ASCII prompts), and the resize follows PIL's Lanczos
  filter without being bit-identical to it.
* The numbers above are CPU timings on one laptop; they are only meant to show the trend.
