# Study guides - one per inference type

Use these to prepare for interviews on **edge / on-device AI deployment**. Each guide has the same layout: the concept, where it lives
in this repo, how to run it, what was measured, trade-offs, interview questions with short answers, and the real problems met while
building it. Numbers come from one laptop (CPU, SmolVLM-256M) and show *trends*, not benchmarks.

| Guide | Topic | Status in this repo |
|---|---|---|
| [01 ONNX Runtime](01_onnxruntime.md) | the full VLM loop: preprocess, vision encoder, KV-cache decode | built and run on the real model |
| [02 TensorRT](02_tensorrt.md) | engine building, FP16/INT8 calibration, CUDA streams | compiles against TensorRT 10.13 headers; not run |
| [03 llama.cpp](03_llamacpp.md) | GGUF, k-quants, mmproj, quantized KV-cache on CPU | built and run |
| [04 vLLM](04_vllm.md) | serving: PagedAttention, continuous batching, streaming clients | client tested against a mock server |
| [05 TensorRT-LLM](05_tensorrt_llm.md) | compiled LLM serving, FP8/INT4 plugins, in-flight batching | client only; concept guide |
| [06 INT8](06_quant_int8.md) | symmetric quantization, per-channel, W8A8, SmoothQuant | built and run |
| [07 FP8](07_quant_fp8.md) | E4M3/E5M2 formats and when they beat INT8 | built and run (software emulation) |
| [08 INT4: AWQ and GPTQ](08_quant_int4_awq_gptq.md) | 4-bit weight-only quantization and packed formats | built and run |
| [09 KV-cache](09_kv_cache.md) | cache size maths, GQA, paging, prefix sharing, quantized cache | built and run |

**Career material and diagrams**

| File | What it is |
|---|---|
| [blockgram.drawio](blockgram.drawio) | 5-page draw.io diagram: end-to-end pipeline, side-by-side comparison of the 9 approaches, quantization + KV-cache map, target edge system (detector -> tracker -> VLM -> agent), repository architecture. Open it in https://app.diagrams.net or the VS Code "Draw.io Integration" extension. |
| [diagrams/](diagrams/) | the same 5 pages as high-resolution PNG (about 6000 px wide, 3x scale, text stays sharp when zoomed): [1 pipeline](diagrams/1_end_to_end_pipeline.png), [2 comparison](diagrams/2_compare_nine_inference_types.png), [3 quantization + KV-cache](diagrams/3_quantization_and_kv_cache_map.png), [4 target system](diagrams/4_target_edge_system.png), [5 repository](diagrams/5_repository_architecture.png) |
| [INTERVIEW_QUESTIONS.md](INTERVIEW_QUESTIONS.md) | 45 staff-level questions (5 per inference type); ONNX Runtime, TensorRT and llama.cpp in depth with strong-answer outlines and follow-ups |
| [JOB_SEARCH.md](JOB_SEARCH.md) | live postings found on 2026-12-17 (staff perception / VLM / inference / forward-deployed) with stated pay, plus gaps and an application checklist |

## How the pieces fit (the one-minute story)

```
picture -> preprocess -> VISION ENCODER -> image tokens -+
                                                         +-> DECODER (prefill, then token by token with a KV-cache) -> text
question -> tokenizer -----------------------------------+
```
* **Where time goes:** the vision encoder + *prefill* are compute-bound and set the time to first token (TTFT). *Decode* is memory-bound:
  every new token reads all weights and the whole KV-cache, so tokens/s depends on bytes moved.
* **Three levers:** run the same math faster (runtimes: 01, 02, 03), move fewer bytes (quantization: 06-08, KV-cache: 09), and serve many users at
  once (vLLM / TensorRT-LLM: 04, 05).
* **Edge rule of thumb:** weight-only 4-bit + quantized KV-cache for decode speed and memory; INT8/FP8 for compute-bound parts when the hardware has them;
  fewer image tokens for prefill.

## Numbers worth remembering (SmolVLM-256M, one laptop CPU)

| Fact | Value |
|---|---|
| Decoder shape | 30 layers, 9 heads, **3 KV heads** (GQA), head dim 64, hidden 576, vocab 49 280 |
| Image tokens per 512x512 tile | 64 (82 prompt tokens in total in this repo; llama.cpp tiling: 877) |
| KV bytes per token | fp32 46 080, fp16 23 040, 8-bit 11 520, 4-bit 5 760 |
| ONNX Runtime fp32 / uint8 / q4 | TTFT 0.8 / 0.5 / 0.7 s; 34 / ~100 / ~145 tokens/s; 1.3 / 0.6 / 0.6 GB RAM |
| INT8 weight error (one matrix) | per-tensor 4.2 % vs per-channel 1.0 % |
| 4-bit output error vs plain rounding | AWQ 94 %, GPTQ 55 % |
| Paged KV-cache | waste 42 % (reserve max length) vs 0.6 % (blocks of 16) |

## A good way to use these in an interview

1. Pick the guide that matches the question (runtime? quantization? serving?).
2. Start with its **"30-second answer"**, then offer one **measured number** from this repo.
3. Mention one **problem you hit and fixed** (each guide lists real ones) - it shows hands-on experience.
