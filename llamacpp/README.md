# llama.cpp sub-project (inference way 03)

Runs SmolVLM through **llama.cpp** (GGUF models, its own CPU kernels, quantized weights and quantized KV-cache) from your own C++
program `src/apps/inference_c++_03_llamacpp.cpp`. It is **completely separate** from the main ONNX Runtime build: it has its own
compiler (a portable GCC), its own build folder (`build-llamacpp/`) and its own scripts. Nothing here changes `build.bat`.

Run everything from the repo root in PowerShell. Needs `git`, `cmake` and `ninja` (main README, Step 0). You do **not** need Visual Studio
for this part. Disk: about 1.3 GB (GCC 0.7 GB, llama.cpp source 0.25 GB, build 0.3 GB) + the GGUF files (0.8 GB).

## Step 1 - One-time setup (portable compiler + llama.cpp source)

```powershell
powershell -ExecutionPolicy Bypass -File llamacpp\setup_llamacpp.ps1
```
Downloads w64devkit (GCC, 66 MB) into `third_party\w64devkit` and clones llama.cpp into `third_party\llama.cpp`.
(llama.cpp needs a newer compiler than old Visual Studio versions, which is why GCC is used here.)

## Step 2 - Build llama.cpp and the program (10-20 minutes the first time)

```powershell
.\llamacpp\build_llamacpp.bat
```
Result:
* `build-llamacpp\app\bin\inference_cpp_03_llamacpp.exe` - the program written for this repo
* `build-llamacpp\llama\bin\llama-mtmd-cli.exe` and `llama-quantize.exe` - llama.cpp's own tools

## Step 3 - Get the GGUF model files (choose ONE way)

llama.cpp uses its own file format (GGUF), so the ONNX files in `models\` cannot be used. You need two files in
`models\SmolVLM-256M-Instruct-GGUF\`: the **text model** and the **vision projector** (`mmproj-...`).

**A) Convert the SmolVLM weights already in this repo** (no download). Needs any Python with `torch transformers numpy sentencepiece`:
```powershell
powershell -ExecutionPolicy Bypass -File llamacpp\convert_to_gguf.ps1 -Python python
```
It creates `SmolVLM-256M-Instruct-f16.gguf` (313 MB), `...-Q8_0.gguf` (167 MB), `...-Q4_K_M.gguf` (119 MB) and
`mmproj-SmolVLM-256M-Instruct-f16.gguf` (181 MB). The quantized versions are produced by llama.cpp's `llama-quantize`.

**B) Download ready-made files** from the Hugging Face page `ggml-org/SmolVLM-256M-Instruct-GGUF` (for example
`SmolVLM-256M-Instruct-Q8_0.gguf` and `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`) and put them in that folder.

## Step 4 - Run

```powershell
$G = "models\SmolVLM-256M-Instruct-GGUF"
.\build-llamacpp\app\bin\inference_cpp_03_llamacpp.exe --model $G\SmolVLM-256M-Instruct-Q8_0.gguf --mmproj $G\mmproj-SmolVLM-256M-Instruct-f16.gguf --image input_images\image_2.jpg
```

| Option | Meaning | Default |
|---|---|---|
| `--model`, `--mmproj` | the two GGUF files (required) | - |
| `--image <file>` | picture (without it a built-in drawing is used) | built-in drawing |
| `--prompt "<text>"` | question | `Describe this image in one sentence.` |
| `--max-new <n>` | tokens to generate | 48 |
| `--threads <n>` | CPU threads (for decode on this small model 2-4 is fastest; for prefill use more) | 4 |
| `--no-fa` | turn flash attention off (needed to be on only for a quantized V-cache) | flash attention on |
| `--kv-k`, `--kv-v` | KV-cache type: `f16`, `q8_0`, `q4_0` (smaller cache, tiny accuracy loss) | `f16` |
| `--ngl <n>` | layers on the GPU (only with a GPU build of llama.cpp) | 0 |

Try the quantization ladder and a quantized cache:
```powershell
.\build-llamacpp\app\bin\inference_cpp_03_llamacpp.exe --model $G\SmolVLM-256M-Instruct-Q4_K_M.gguf --mmproj $G\mmproj-SmolVLM-256M-Instruct-f16.gguf --image input_images\image_2.jpg --kv-k q8_0 --kv-v q8_0
```
llama.cpp prints a lot of log lines first; the summary table (`prefill`, `TTFT`, `decode`, `peak RSS`) and `TEXT:` are at the end.
llama.cpp's own demo tool does the same job: `build-llamacpp\llama\bin\llama-mtmd-cli.exe -m <model> --mmproj <mmproj> --image <file> -p "Describe"`.

## Measured here (CPU, 8 threads; your numbers will differ)

| Model | KV-cache | prefill (877 tokens) | decode | RAM |
|---|---|---|---|---|
| Q8_0 | f16 | ~13 s | ~14 tok/s | ~540 MB |
| Q4_K_M | f16 | ~13 s | ~13 tok/s | ~510 MB |
| Q4_K_M | q8_0 | ~13 s | ~13 tok/s | ~470 MB |

**Why the prefill is slow compared with the ONNX Runtime program:** llama.cpp follows the official SmolVLM recipe and cuts a big
picture into 12 tiles of 512x512 plus separators (877 tokens). The ONNX Runtime program uses a single tile (82 tokens). The two are
not an equal comparison. Quantization mostly saves memory here; on this small model the speed is dominated by the picture tokens.

## If the build breaks

llama.cpp changes its C API often. The program was written against the llama.cpp version cloned on 2026-12-16 (commit `95c3a09`).
If a later clone does not compile, check out that commit: `git -C third_party\llama.cpp fetch --depth 1 origin 95c3a09 && git -C third_party\llama.cpp checkout 95c3a09`, then run Step 2 again.
