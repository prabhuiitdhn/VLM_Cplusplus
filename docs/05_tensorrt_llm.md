# 05 - TensorRT-LLM: compiled LLM serving for NVIDIA GPUs

**30-second answer:** *TensorRT-LLM builds optimised GPU engines for LLMs: fused attention kernels, in-flight batching, a paged KV-cache and low-precision paths
(FP8, INT4-AWQ, INT8-SmoothQuant). It is the highest-performance NVIDIA route and also a server; from C++ I call it through the same OpenAI-style client as vLLM.*

> **Status:** concept guide + a thin client. The client is built and tested against the mock server only. TensorRT-LLM needs Linux and a recent NVIDIA GPU (Ampere or newer
> in current releases - check the support matrix), so it cannot run on the author's Turing T1200. Supported multimodal models change between releases; verify SmolVLM/Idefics3.

## 1. Concept

* **Workflow (engine style):** convert a Hugging Face checkpoint -> (optionally) quantize with NVIDIA TensorRT Model Optimizer (FP8, INT4-AWQ, INT8-SmoothQuant)
  -> `trtllm-build` creates TensorRT engines -> run with the runtime/executor or serve (`trtllm-serve`, Triton). Newer releases also offer a PyTorch-backend path without separate build.
* **Why faster than plain PyTorch/ONNX:** fused attention (flash/paged), plugins for GEMM and attention, CUDA graphs, tensor/pipeline parallelism, in-flight batching,
  paged KV-cache with optional FP8/INT8 cache, speculative decoding.
* **Multimodal pattern:** the vision encoder usually runs as a *separate* engine (like our file 02); its embeddings are passed to the LLM engine as a "prompt embedding table"
  at the image-token positions - the same idea as our embedding merge in file 01.

## 2. How it connects to this repo

| Idea | In this repo |
|---|---|
| Separate vision encoder engine + LLM engine | [`02_tensorrt.md`](02_tensorrt.md) (vision) and the merge in `VlmPipeline::generate` |
| Paged KV-cache, prefix sharing, FP8/INT8 cache | simulated in [`09_kv_cache.md`](09_kv_cache.md) |
| FP8 / INT4-AWQ / INT8-SmoothQuant numerics | [`06`](06_quant_int8.md), [`07`](07_quant_fp8.md), [`08`](08_quant_int4_awq_gptq.md) |
| Calling a serving endpoint | [`inference_c++_05_trtllm_client.cpp`](../src/apps/inference_c++_05_trtllm_client.cpp) (shares `openai_client.hpp` with 04) |

## 3. Run (when you have a server)

```powershell
.\build\bin\inference_cpp_05_trtllm_client.exe --host 127.0.0.1 --port 8001 --model <name the server reports> --image input_images\image_1.jpg
.\build\bin\mock_openai_server.exe --port 8001     # to test the client without a GPU
```

## 4. Measured

Nothing measured here (no supported GPU). Do not quote numbers for this one; present it as architecture knowledge plus a working client.

## 5. Trade-offs

* **Pros:** best throughput/latency on NVIDIA data-centre GPUs, rich quantization (FP8 on Hopper/Ada), in-flight batching, production tooling (Triton).
* **Cons:** NVIDIA-only, long engine build per GPU/config, version churn, steep learning curve, model support lags behind Hugging Face.
* **Choose it when:** you serve a supported LLM at scale on NVIDIA hardware and squeeze cost per token.

## 6. Interview questions

**TensorRT vs TensorRT-LLM?** TensorRT optimises general graphs. TensorRT-LLM adds LLM-specific parts: attention kernels, KV-cache management, batching scheduler, sampling,
multi-GPU communication, quantization recipes.

**What is in-flight batching?** The same as continuous batching: sequences enter and leave the batch at every iteration instead of waiting for a whole batch to finish.

**Why is FP8 attractive?** Half the memory traffic of FP16 for weights, activations and KV-cache, with hardware FP8 tensor cores (Hopper/Ada) and a floating exponent that tolerates
outliers (see [07](07_quant_fp8.md)).

**AWQ vs SmoothQuant vs FP8 - which when?** AWQ (INT4 weight-only) for memory-bound decode and small batches; SmoothQuant (INT8 W8A8) to use INT8 tensor cores when compute-bound;
FP8 where hardware supports it, with the simplest accuracy story.

**How are images handled in a multimodal engine?** Vision encoder engine produces embeddings; the LLM receives them as prompt-embedding-table entries instead of token ids.

**What breaks portability?** Engines are tied to GPU architecture, TensorRT-LLM version and build options (max batch, max sequence length), so each target needs its own build.

**How would you compare it fairly with vLLM?** Same model, precision, prompt/output lengths and concurrency; report TTFT, inter-token latency and throughput.

## 7. Notes

* The client is identical to file 04 on purpose: both engines expose the OpenAI-style API, which is how services are decoupled from the engine.
* Default port 8001 in the example avoids clashing with a vLLM server on 8000.

## 8. Say it in 30 seconds

"TensorRT-LLM compiles the decoder into GPU engines with fused paged attention and FP8 or INT4 kernels, and batches requests in flight. The vision tower is a separate engine whose
embeddings are injected like my embedding merge. I can't run it on a Turing laptop, so I built the OpenAI-style client and the supporting experiments instead."
