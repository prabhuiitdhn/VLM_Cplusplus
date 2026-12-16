# 01 - ONNX Runtime: the complete VLM loop in C++

**30-second answer:** *I wrote the whole vision-language pipeline in C++ on ONNX Runtime: Lanczos resize, vision encoder, embedding merge,
prefill, and a KV-cache decode loop with my own tokenizer. fp32 gives 34 tokens/s on CPU; 4-bit weights give about 145 tokens/s and half the RAM.*

## 1. Concept

ONNX is a model file format (a graph of operators). **ONNX Runtime (ORT)** loads the graph, optimises it (constant folding, operator fusion) and runs
it on a chosen **execution provider** (CPU by default; CUDA, TensorRT, DirectML... optional). SmolVLM is exported as three graphs:

| Graph | Input -> output |
|---|---|
| `vision_encoder` | `pixel_values [1,1,3,512,512]` (+ mask) -> `image_features [64, 576]` |
| `embed_tokens` | `input_ids [1,T]` -> `inputs_embeds [1,T,576]` |
| `decoder_model_merged` | `inputs_embeds`, `attention_mask`, `position_ids`, `past_key_values.*` -> `logits`, `present.*` |

"Merged" means one decoder graph serves both **prefill** (many tokens, empty cache) and **decode** (one token, growing cache).

## 2. How it works here

```
image -> resize_lanczos 512x512 -> (x/255-0.5)/0.5 -> vision encoder -> 64 vectors
prompt text -> BPE tokenizer -> ids (82 tokens, 64 of them <image>) -> embed_tokens -> overwrite <image> rows with the 64 vectors
prefill: decoder(all 82 embeddings, empty cache)  -> logits of the last position -> argmax = first token      (TTFT stops here)
decode : embed(last token) -> decoder(1 embedding, cache) -> argmax ... until <end_of_utterance> or --max-new
```

| What | Where |
|---|---|
| The generate loop (steps above) | [`VlmPipeline::generate`](../src/engine/vlm_pipeline.cpp) |
| KV-cache hand-over (`present.*` becomes next `past_key_values.*`) | [`OrtDecoder::forward`](../src/engine/ort_decoder.cpp) |
| Vision encoder session | [`OrtVisionEncoder::encode`](../src/engine/ort_vision_encoder.cpp) |
| Tensor helpers, variant file selection, LFS-pointer check | [`ort_util.hpp`](../src/engine/ort_util.hpp) |
| Tokenizer (byte-level BPE), prompt format | [`tokenizer.cpp`](../src/core/tokenizer.cpp), [`prompt.cpp`](../src/core/prompt.cpp) |
| Resize / normalize | [`image.cpp`](../src/core/image.cpp) |
| Program entry | [`inference_c++_01_onnxruntime.cpp`](../src/apps/inference_c++_01_onnxruntime.cpp) |

## 3. Run

```powershell
.\build\bin\inference_cpp_01_onnxruntime.exe --image input_images\image_1.jpg
.\build\bin\inference_cpp_01_onnxruntime.exe --image input_images\image_1.jpg --variant _uint8   # or _q4
.\build\bin\inference_cpp_01_onnxruntime.exe --show-prompt                                       # token-id sanity check
```

## 4. Measured (one laptop CPU)

| Variant | Time to first token | Decode | RAM |
|---|---|---|---|
| fp32 | 0.84 s (vision 0.76 s + prefill 0.08 s) | 34 tok/s | 1.3 GB |
| uint8 | 0.51 s | ~105 tok/s | 0.59 GB |
| q4 | 0.68 s | ~145 tok/s | 0.58 GB |

Vision encoding dominates TTFT (about 90 %); decode is a different regime (memory-bound).

## 5. Trade-offs

* **Pros:** one portable runtime (CPU, CUDA, TensorRT, DirectML, mobile), good graph optimiser, stable C API, quantized graphs ready to use.
* **Cons:** the KV-cache is copied every step (ORT allocates new `present` tensors); no paged attention or batching of many users; LLM-specific kernels are
  behind dedicated engines (llama.cpp, TensorRT-LLM) or the ORT-GenAI library.
* **Choose it when:** you need one deployment path across many devices, or the model is small/vision-heavy.

## 6. Interview questions

**What is the difference between prefill and decode?** Prefill processes the whole prompt in one pass (compute-bound, sets TTFT). Decode produces one token per
pass and re-reads weights and cache every time (memory-bound, sets tokens/s).

**Why a KV-cache?** Attention needs the keys and values of all earlier tokens. Caching them turns the cost of each new token from O(T) recomputation of the whole
prefix into O(T) reads of stored tensors, and avoids recomputing the 82-token prompt for every output token.

**How do the image features enter the language model?** The vision encoder outputs vectors in the decoder's embedding space; they overwrite the embeddings of the
`<image>` placeholder tokens. The decoder then treats them like any other token embeddings.

**Why does `--variant _int8` fail on CPU?** The int8 vision graph uses the `ConvInteger` operator with int8 weights, and ORT's CPU provider has no kernel for that
combination. The `_uint8` variant (uint8 weights) works.

**What are `attention_mask` and `position_ids` for?** The mask says which past+current positions are valid; position ids give each new token its absolute position
(needed for rotary embeddings). With a cache they must continue from the cache length, not from 0.

**How would you make this faster?** Pre-allocated KV buffers with IO binding instead of per-step tensors; CUDA/TensorRT provider for the vision encoder; fewer image
tokens (smaller image or crops); quantized weights; batching several requests.

**Execution provider vs runtime?** The runtime schedules the graph; each provider supplies kernels for a subset of operators. Unsupported operators fall back to CPU.

## 7. Problems met (good stories)

* `Ort::Value::CreateTensor` does **not copy**: the buffer must outlive `Run()`; masks use a storage vector for that reason.
* `Ort::Value` is move-only: the old cache is moved into the input list and replaced by the outputs after each step.
* An empty cache is a tensor with a 0-length dimension; some ORT builds need a non-null pointer for it.
* The old Visual Studio 2017 compiler could not compile four `constexpr` lines in the ORT header; the setup script patches them.
* Model files were Git LFS *pointers* (130 bytes) after a plain clone -> the program now detects this and prints the fix.

## 8. Say it in 30 seconds

"I split a VLM into vision encoder, embedding table and a merged decoder, ran all three in ORT from C++, wrote the tokenizer and the generate loop, and handed the
`present` tensors back as `past_key_values`. TTFT is vision-bound, decode is memory-bound, and 4-bit weights gave about 4x decode speed at half the memory."
