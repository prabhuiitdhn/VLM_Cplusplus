# 03 - llama.cpp: GGUF, k-quants and a quantized KV-cache on CPU

**30-second answer:** *llama.cpp is a dependency-light C++ engine with its own file format (GGUF), its own tensor library (ggml) and CPU/GPU kernels for many
quantization types. I call its C API from my own program: load the text model and the vision projector (mmproj), let `libmtmd` encode the picture, then run a greedy
decode loop with a quantized KV-cache.*

## 1. Concept

* **GGUF:** one file holding metadata, tokenizer and tensors, memory-mapped on load (fast start, shared pages).
* **ggml:** builds a compute graph per step and runs it on the CPU (SIMD) or GPU back-ends; no Python, no big framework.
* **Quantization types** (weights stored in blocks):

| Type | Layout | Bits per weight |
|---|---|---|
| `f16` | plain half floats | 16 |
| `Q8_0` | blocks of 32 int8 + one fp16 scale | 8.5 |
| `Q4_K_M` | "k-quant": super-blocks of 256 values, sub-blocks with 6-bit scales/mins; mixed with higher-precision types for sensitive tensors | about 4.5-5 |

* **Multimodal:** the text model and the vision tower are separate files (`model.gguf` + `mmproj-*.gguf`). `libmtmd` ("multimodal") tokenizes the prompt with a media marker,
  runs the vision encoder on the picture and feeds the image embeddings into the decoder (`mtmd_helper_eval_chunks`).
* **KV-cache types:** `--kv-k` / `--kv-v` store the cache as `f16`, `q8_0` or `q4_0`. A quantized V-cache requires **flash attention**.

## 2. How it works here

| Step | Code ([`inference_c++_03_llamacpp.cpp`](../src/apps/inference_c++_03_llamacpp.cpp)) |
|---|---|
| Load model + context (KV types, flash attention) | `llama_model_load_from_file`, `llama_init_from_model`, `cp.type_k/type_v` |
| Load the vision projector | `mtmd_init_from_file(mmproj, model, params)` |
| Prompt with picture marker | `"<|im_start|>User:" + mtmd_default_marker() + question + "<end_of_utterance>\nAssistant:"` |
| Picture -> tokens -> prefill | `mtmd_helper_bitmap_init_from_file`, `mtmd_tokenize`, `mtmd_helper_eval_chunks` |
| Decode loop | `llama_sampler_sample` (greedy), `llama_decode` one token at a time, stop on `llama_vocab_is_eog` |
| Separate sub-project | [`llamacpp/`](../llamacpp/README.md): portable GCC, `setup_llamacpp.ps1`, `build_llamacpp.bat`, `convert_to_gguf.ps1` |

## 3. Run

```powershell
.\llamacpp\setup_llamacpp.ps1 ; .\llamacpp\build_llamacpp.bat ; .\llamacpp\convert_to_gguf.ps1 -Python python
$G = "models\SmolVLM-256M-Instruct-GGUF"
.\build-llamacpp\app\bin\inference_cpp_03_llamacpp.exe --model $G\SmolVLM-256M-Instruct-Q4_K_M.gguf --mmproj $G\mmproj-SmolVLM-256M-Instruct-f16.gguf --image input_images\image_2.jpg --kv-k q8_0 --kv-v q8_0
```
(use `powershell -ExecutionPolicy Bypass -File ...` for the two `.ps1` scripts, see [`llamacpp/README.md`](../llamacpp/README.md)).

## 4. Measured (CPU, 8 threads, 877 prompt tokens)

| Text model | KV-cache | Prefill | Decode | Peak RAM | File size |
|---|---|---|---|---|---|
| Q8_0 | f16 | 13.1 s | 14.0 tok/s | 541 MB | 167 MB |
| Q4_K_M | f16 | 13.0 s | 13.3 tok/s | 514 MB | 119 MB |
| Q4_K_M | q8_0 | 13.3 s | 12.8 tok/s | 474 MB | 119 MB |

Reading it: prefill is dominated by the 12 picture tiles (877 tokens), not by weight precision; quantization shrinks files and RAM; the quantized cache saves memory but on
a 256M model with a short context it does not speed things up (little cache to read, extra dequantization work).

**Tuning experiment (Q4_K_M, f16 cache, same picture; i7-11850H, 8 cores / 16 threads):**

| `--threads` | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| Prefill | 32.3 s | 19.6 s | 15.9 s | 13.0 s |
| Decode | 21.6 tok/s | 20.0 tok/s | 13.8 tok/s | 13.3 tok/s |

Prefill is compute-bound and scales with threads; decode on this tiny model is **overhead-bound** (small matrices, many small operators, per-operator thread synchronisation), so more threads make it
*slower*. Turning flash attention off (`--no-fa`) at 2 threads raised decode from about 15 to 28 tok/s. Even so, ONNX Runtime's 4-bit graph decoded at ~145 tok/s on the same machine with a shorter context,
so part of the gap is **unexplained** - things to profile next: per-operator time, physical-core pinning, AVX-512/VNNI use in the GCC build, the effect of the 877-token context, and the official prebuilt llama.cpp binary.

## 5. Trade-offs

* **Pros:** tiny dependency footprint, runs everywhere (CPU first), many quantization types, great for laptops/phones/edge boxes, built-in sampling, grammar, server mode.
* **Cons:** LLM-centred (vision support is newer and model-specific); the C API changes often; not a general runtime for arbitrary models.
* **Choose it when:** you want an LLM/VLM on a CPU or mixed CPU/GPU device with minimal footprint.

## 6. Interview questions

**GGUF vs ONNX vs safetensors?** safetensors = raw weights only; ONNX = compute graph + weights for a general runtime; GGUF = weights + tokenizer + metadata for llama.cpp's
fixed set of architectures (the graph is built in code).

**What is a k-quant?** Weights are grouped in 256-value super-blocks with per-sub-block scales (and mins) that are themselves quantized; "_M" means a medium mix where more
sensitive tensors get more bits. Better quality than a flat 4-bit format at similar size.

**Why did the token-embedding tensor become Q5_0 inside my Q4_K_M file?** k-quants need the row length to be a multiple of 256; the embedding rows have 576 values, so
`llama-quantize` falls back to a different type (it printed this warning). Good example of a real constraint.

**What is mmap and why does it matter?** The file is mapped into memory; pages load on demand and are shared between processes, so startup is fast and RAM is not doubled.

**Why does a quantized V-cache need flash attention?** The fused kernel can dequantize V blocks on the fly; the non-fused path assumes unquantized V.

**Why was prefill so slow compared with ONNX Runtime?** The official recipe splits a big picture into tiles (12 tiles + separators = 877 tokens vs 82 for one tile).

**How does llama.cpp parallelise on CPU?** A thread pool splits matrix multiplications across rows; AVX2/AVX512/NEON kernels handle quantized dot products.

**mmproj?** The "multimodal projector" file: the vision tower plus the layer that maps image features into the text model's embedding space.

## 7. Problems met

* The C API had drifted: `mtmd_input_text` gained `text_len`, the bitmap helper now returns a wrapper struct and takes extra arguments, `llama_batch_get_one` is deprecated.
* The converter script needed newer `torch` dtypes than the installed torch; a 3-line shim (never used for fp16 weights) solved it without touching the environment.
* Static libraries are named `ggml.a` (no `lib` prefix) and `libmtmd` also needs the bundled image decoder (`vendor-wuffs`); the link step failed until both were included.
* GCC needs `#include <stdexcept>` that MSVC pulled in implicitly.
* llama.cpp needs a newer C++ compiler than the VS2017 toolchain, so a portable GCC is downloaded for this sub-project only.

## 8. Say it in 30 seconds

"I converted the Hugging Face weights to GGUF, quantized with `llama-quantize` to Q8_0 and Q4_K_M, and drove llama.cpp's C API plus libmtmd from my own C++: image to tokens,
prefill, then a greedy loop with an 8-bit KV-cache. The model file shrank from 313 MB to 119 MB and RAM stayed around 0.5 GB."
