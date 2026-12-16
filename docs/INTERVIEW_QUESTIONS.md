# Interview question bank - edge AI / VLM deployment (staff level)

Five questions per inference type (45 in total). The **first three types (ONNX Runtime, TensorRT, llama.cpp)** get the deepest treatment: for each question you
get what the interviewer is really testing, a strong answer outline, likely follow-ups and the evidence you can quote from this repo. Types 04-09 have compact answers.
Short refreshers per topic are in the study guides ([`README.md`](README.md)); job targets are in [`JOB_SEARCH.md`](JOB_SEARCH.md).

**How to answer at staff level:** state the *trade-off* first, give one *number you measured*, name the *failure mode*, and say how you would *validate* the choice.
Numbers marked "(measured here)" come from one laptop (Intel i7-11850H, 8 cores / 16 threads, CPU only) with SmolVLM-256M - quote them as examples, not benchmarks.
Where something was *not run* (TensorRT, TensorRT-LLM, real vLLM) the text says so - say that too; it builds trust.

---

# Part 1 - Deep dive

## 01 ONNX Runtime

### Q1. Walk me through a VLM inference end to end. Where does the time go, and how would you halve the time to first token?

**Tests:** whether you understand the pipeline, prefill vs decode, and can reason from measurements instead of guessing.

**Strong answer**
* Pipeline: preprocess (resize/normalize) -> vision encoder -> image features -> overwrite the `<image>` rows of the prompt embeddings -> **prefill** the decoder over all prompt tokens
  (fills the KV-cache, yields the first token) -> **decode** one token at a time.
* Measured here (fp32, CPU): TTFT 0.84 s = vision 0.76 s + prefill 0.08 s + preprocess 0.01 s. So **vision dominates TTFT (about 90 %)**, not the language model.
* Levers for TTFT, in order of payoff: (1) smaller/cheaper vision input - one 512x512 tile = 64 image tokens, a tiled image = 877 tokens; (2) quantize or accelerate the vision encoder
  (uint8 graph: TTFT 0.51 s; a GPU/TensorRT engine for a ViT is typically a large factor); (3) overlap preprocessing with the previous request; (4) cache the image features if the same picture is asked again.
* Decode is a different problem: memory-bound, fixed by weight/KV quantization (q4: ~145 tok/s vs 34 tok/s fp32, measured here).

**Follow-ups:** "What if the image is 4K?" (tiling multiplies tokens; crop/ROI or lower resolution). "How do you verify the gain?" (p50/p95 over >=30 runs after warm-up, same image set).

**Evidence:** `VlmPipeline::generate` timing fields; [`01_onnxruntime.md`](01_onnxruntime.md).

### Q2. Your decode loop gets slower as the context grows and memory keeps rising. Explain the KV-cache handling in ONNX Runtime and how you would fix it.

**Tests:** KV-cache mechanics, memory behaviour, practical optimisation.

**Strong answer**
* The merged decoder takes `past_key_values.{i}.key/value` (shape `[1, kv_heads, seq, head_dim]`) and returns `present.*` = past + the new token. My loop moves the `present` tensors into the next call's inputs.
* ORT allocates a **new, longer tensor every step** and copies the old contents: O(seq) memory traffic and allocator churn per token, plus fragmentation.
* Size is predictable: `2 x layers x kv_heads x head_dim x tokens x bytes` = 46 080 B/token fp32 for this model (3 KV heads, GQA), i.e. 3.8 MB for the 82-token prompt.
* Fixes: (a) **IO binding with a pre-allocated cache** of max length and a decoder graph that writes in place (needs a graph exported for static/in-place cache); (b) a ring/paged layout for long contexts;
  (c) shrink it - GQA, 8-bit cache (measured: identical answer at 8/6/4 bits, changes at 3); (d) limit context (sliding window / drop image tokens after use if the task allows).
* Always cap `--max-new` and the prompt length so worst-case memory is bounded.

**Follow-ups:** "Why not recompute instead of caching?" (prefill cost per token would be O(T) full passes). "What changes with batch > 1?" (padding/masks, per-sequence lengths -> paged cache).

**Evidence:** `OrtDecoder::forward`, [`09_kv_cache.md`](09_kv_cache.md) (quantized cache experiment).

### Q3. The INT8 model crashes on CPU with "Could not find an implementation for ConvInteger", but the uint8 model works. Explain, and how would you profile why a model is slower than expected?

**Tests:** execution providers, operator coverage, real debugging method.

**Strong answer**
* ORT = runtime + **execution providers**; each provider implements a set of (operator, type) kernels. The int8 vision graph contains `ConvInteger` with *int8* weights; the CPU provider only implements the uint8 combination, so session creation fails. Fix: use a graph quantized for the provider (uint8 here), or a provider that has the kernel, or re-quantize (static QDQ format, which is portable).
* Dynamic quantization produces `MatMulInteger/ConvInteger`; static quantization produces QDQ nodes that providers fuse into int8 kernels.
* Performance method: (1) warm up, then measure p50/p95 on a fixed input; (2) enable ORT profiling (`SessionOptions::EnableProfiling`) and look at per-node time and which provider ran each node (CPU **fallbacks** of unsupported ops are a classic hidden cost);
  (3) check threading (`intra_op_num_threads` vs physical cores) and graph optimisation level; (4) look at memory: arena growth, copies at provider boundaries; (5) compare against a roofline (bytes read / bandwidth vs FLOPs / peak).
* Measured here: fp32 34 tok/s -> uint8 ~105 -> q4 ~145; RAM 1.3 GB -> 0.6 GB.

**Follow-ups:** "How do you know a node fell back to CPU?" (profile output, verbose logging of partitioning). "Why can quantization make a model slower?" (dequantize overhead, no int8 kernel, extra Q/DQ nodes).

**Evidence:** the error hint added to program 01; [`06_quant_int8.md`](06_quant_int8.md).

### Q4. How do you prove your C++ implementation is correct against the Python/HF reference?

**Tests:** engineering rigour; numerical validation strategy.

**Strong answer**
* Validate **layer by layer**, cheapest first: (1) tokenizer ids identical for a corpus of prompts (`--show-prompt` prints count/ids; expect 64 `<image>` tokens, `<end_of_utterance>` at the end);
  (2) preprocessing: max-abs and cosine difference of the `pixel_values` tensor vs the Python processor (mine uses a PIL-style Lanczos, not bit-identical - quantify it); (3) vision features: cosine similarity > 0.999;
  (4) first-token logits: top-5 overlap and max difference; (5) greedy decoding over N tokens must match token for token on several images (divergence point is informative).
* Use golden files in CI; tolerance depends on dtype (fp32 ~1e-4, fp16/int8 looser) and quantized models are judged by task metrics, not bit equality.
* Known approximations in this repo are documented (non-ASCII tokenizer rule, resize filter, single tile vs official tiling) - state them instead of hiding them.

**Follow-ups:** "The first 10 tokens match then diverge - what do you check?" (position ids/attention mask off by one, KV-cache not updated, fp accumulation order; compare logits at the first differing step).

**Evidence:** `--show-prompt`, the self-tests in `tests/test_core.cpp`, README "Notes".

### Q5. You must ship this as a product component. What changes between this lab and production?

**Tests:** staff-level thinking beyond the happy path.

**Strong answer**
* **Latency SLOs:** report p50/p95/p99, not mean; warm-up at start; pin threads; avoid allocations in the hot path; fixed shapes; bounded queues with drop policy.
* **Robustness:** validate inputs (bad/huge images), handle OOM, timeouts, model-file integrity (hash), clear errors (we already detect Git-LFS pointer files).
* **Model lifecycle:** versioned models, A/B or shadow runs, rollback, signed updates, quantization re-validation on every model change.
* **Observability:** per-stage timings, token counts, memory, error counters; sample-based quality checks.
* **Build/deploy:** reproducible builds (CMake, pinned dependency versions), CI with the self-tests and a performance regression gate, licensing review (ORT MIT, SmolVLM Apache-2.0).
* **Architecture:** gate the expensive VLM with a cheap detector/tracker so it runs on events (the project's intended pattern), run it on a separate thread with a bounded queue.
* **Safety/regulated settings:** deterministic fallback path, no LLM in the safety loop (your ASIL-D background is an asset here).

**Follow-ups:** "What would you monitor to detect silent quality degradation?" (distribution drift of inputs, answer length/format, golden-set accuracy).

---

## 02 TensorRT (compile-checked in this repo, not run - say so)

### Q1. What does TensorRT actually do to my model, and why is an engine not portable between machines?

**Tests:** conceptual depth rather than API recall.

**Strong answer**
* Pipeline: parse ONNX into a network -> graph optimisation (constant folding, dead-code removal, **layer/tensor fusion** such as conv+bias+activation, reformat elimination) -> **precision selection** (FP32/FP16/INT8) ->
  **tactic auto-tuning**: for each layer it times candidate kernels *on the actual GPU* -> memory planning -> serialised engine.
* Because tactics are chosen by timing on a specific architecture (SM version, number of SMs, memory) and use that TensorRT version's kernel library, the engine is tied to **GPU model + TensorRT version (+ CUDA/driver
  constraints)**. Build per target SKU, pin versions, store the **timing cache** to speed rebuilds, and keep the ONNX as the portable source of truth.
* Operational pattern: build in CI per hardware class (or on first run on the device and cache), version the engine with `{model hash, TRT version, GPU, precision, shapes}`.

**Follow-ups:** "Can I ship one engine for T1200 and Orin?" (no). "Version-compatible engines?" (an option in newer releases with trade-offs: not all features/perf).

**Evidence:** `build_engine()` in [`02_tensorrt.md`](02_tensorrt.md) / `src/apps/inference_c++_02_tensorrt.cpp`.

### Q2. After INT8 conversion accuracy dropped by 3 points. Give me your debugging plan.

**Tests:** systematic quantization debugging.

**Strong answer**
1. **Check calibration data**: is it representative (same preprocessing, enough images, covers rare conditions)? The entropy calibrator picks clipping thresholds from the histograms it sees; 1 synthetic image gives poor scales (the program warns).
2. **Find the sensitive layers**: build FP32/FP16 vs INT8 and compare per-layer outputs (cosine / MSE) - TensorRT's polygraphy or layer-wise comparison; typical culprits are the first/last layers, attention softmax/layernorm paths, depthwise convolutions, detection heads.
3. **Mixed precision**: force those layers to FP16 (`precision constraints`) and keep the rest INT8; measure latency vs accuracy.
4. **Method change**: different calibrator (min-max vs entropy vs percentile), per-channel weight scales, or move to **explicit quantization** (Q/DQ nodes from QAT or ModelOpt) - implicit calibrators are deprecated in TensorRT 10.
5. **QAT** if PTQ cannot reach the target; **SmoothQuant**-style rebalancing for activation outliers (see [`06`](06_quant_int8.md)).
6. Report accuracy on the *task* metric and latency together; accept INT8 only where the Pareto point justifies it.

**Follow-ups:** "FP16 overflow?" (large activations in some layers -> keep those in FP32). "Why can INT8 be slower?" (reformat layers between precisions, kernels not available).

### Q3. Latency vs throughput: how do you choose shapes, batch size and streams? When do you use CUDA graphs?

**Tests:** performance reasoning for real-time systems.

**Strong answer**
* Real-time inference (one camera, hard deadline) -> **batch 1, static shape**, optimise latency; offline/multi-stream -> larger batch for throughput, accept latency.
* **Optimization profiles**: min/opt/max for dynamic dims; the engine is tuned for `opt`. Dynamic shapes cost performance and complexity; here all shapes are fixed (1x1x3x512x512).
* **Streams:** work on one stream is serial; use separate streams to overlap host-to-device copy, compute and device-to-host for consecutive frames (double/triple buffering) and with pinned memory (page-locked) so copies are truly asynchronous.
* **CUDA graphs** capture a fixed sequence of launches and replay it with one launch call - removes CPU launch overhead, most valuable for many small kernels (small models, decode steps). Requires static shapes/addresses.
* Measure with CUDA events (GPU time), not just wall clock; check GPU utilisation to see whether the CPU or the GPU is the bottleneck.

**Follow-ups:** "My GPU is 40 % utilised at batch 1 - now what?" (overlap frames, multiple streams/contexts, move preprocessing to GPU, or batch across cameras).

**Evidence:** the code uses one stream with pageable buffers - state it as a known improvement (pinned memory, double buffering).

### Q4. Design a 4-camera perception pipeline on a Jetson that must hold 30 FPS per camera. Where are the bottlenecks and what do you do?

**Tests:** system design for edge AI (your target role).

**Strong answer**
* Budget: 33 ms per frame per camera; 4 cameras = 120 frames/s aggregate. Identify stages: capture/ISP -> decode/convert -> resize/normalize -> inference -> post-process (NMS/tracking) -> output.
* **Zero-copy/GPU-resident path:** capture into pinned/NVMM buffers (GStreamer/DeepStream or V4L2 + CUDA), do resize/normalize with a **CUDA kernel or VPI/NPP** on the GPU, never bounce through the CPU.
* **Inference:** TensorRT FP16/INT8, batch the four cameras into one batch (throughput) while checking worst-case latency; use **DLA** for suitable layers to offload the GPU; fixed shapes; CUDA graphs.
* **Concurrency:** one thread per camera for capture, one inference thread with a bounded queue (drop oldest), separate streams for copy/compute.
* **Power/thermal:** pick the power mode (nvpmodel), lock clocks for benchmarking, watch thermal throttling in the field; benchmark at the *worst* thermal state, not cold.
* **Measure:** per-stage timings with timestamps carried through the pipeline; end-to-end latency percentiles; dropped-frame counter.
* **Heavy models (VLM):** run only on **events** (detector + tracker gate) in a low-priority queue so the real-time path never waits.

**Follow-ups:** "The detector alone fits but adding the tracker misses deadlines - what do you check?" (CPU-bound post-processing, memory copies, thread contention, moving NMS to GPU).

### Q5. TensorRT vs the ONNX Runtime TensorRT execution provider vs TensorRT-LLM vs a custom plugin: how do you choose?

**Tests:** judgement on tooling trade-offs.

**Strong answer**
| Option | Choose when | Cost |
|---|---|---|
| Native TensorRT (this repo) | maximum control: precision per layer, profiles, streams, calibrators, memory | most code, build/versioning burden |
| ORT + TensorRT EP | want one API across devices, quick wins; unsupported ops fall back to CUDA/CPU automatically | less control, engine caching/subgraph partitioning surprises |
| TensorRT-LLM | LLM/VLM *decoder* serving on NVIDIA at scale: fused attention, in-flight batching, paged KV, FP8/INT4 | Linux, recent GPUs, long builds, model support lag |
| Custom plugin | an operator TensorRT cannot express/fuse (custom attention, NMS variants) | CUDA kernel development and maintenance |
* Decision drivers: hardware targets (only NVIDIA?), latency budget, team skills, model churn, and maintainability. Prefer the **simplest path that meets the SLO**.
* Validate any choice with the same benchmark protocol (warm-up, p95, same inputs) and a numerical comparison against the reference.

**Follow-ups:** "ONNX op unsupported in TensorRT - options?" (rewrite the graph, plugin, split the model and run that part elsewhere, upgrade TensorRT).

---

## 03 llama.cpp

### Q1. Explain GGUF, ggml and k-quants. How do you pick a quantization type for a device?

**Tests:** knowledge of the llama.cpp ecosystem and practical selection.

**Strong answer**
* **GGUF**: single file with metadata, tokenizer and tensors, memory-mapped. **ggml**: C tensor library that builds a compute graph per step and runs it with SIMD CPU kernels or GPU back-ends.
* **Types:** `f16` baseline; `Q8_0` = blocks of 32 int8 + fp16 scale (8.5 bits/weight, near-lossless); `Q4_K_M` = k-quant: 256-value super-blocks with quantized sub-block scales/mins, mixed with higher-precision types
  for sensitive tensors (about 4.5-5 bits). Measured here: 313 MB f16 -> 167 MB Q8_0 -> 119 MB Q4_K_M.
* **Selection:** start from the memory budget (weights + KV + activations must fit with headroom), then quality (perplexity or task metric on *your* data), then speed. Q8_0 when memory allows; Q4_K_M as the usual edge default;
  go lower only with a measured quality check. Small models degrade faster than large ones.
* Real-world detail: k-quants need row lengths divisible by 256; the 576-wide token embedding **fell back to Q5_0** (the converter warns) - an example of "know your tensor shapes".

**Follow-ups:** "Why is the vision projector kept at f16?" (small, sensitive, and not the bottleneck). "imatrix?" (importance matrix from calibration text improves low-bit quality).

**Evidence:** [`03_llamacpp.md`](03_llamacpp.md), the `llama-quantize` output.

### Q2. Estimate decode speed from first principles, then explain why you measured something different.

**Tests:** roofline thinking; honesty about measurements.

**Strong answer**
* Decode is memory-bound: each token reads (almost) all weights plus the KV-cache, so `tokens/s <= memory bandwidth / bytes per token`. The Q4_K_M model is 119 MB; with ~50 GB/s theoretical bandwidth (typical dual-channel DDR4-3200 laptop - check your own)
  the ceiling is ~400 tokens/s.
* **Measured here (CPU, 877-token context): 13-28 tok/s** - far below the ceiling. So this small model is **not bandwidth-bound; it is overhead-bound**: tiny matrices (576x576), many small operators per layer (30 layers), thread synchronisation per operator, graph set-up per token.
* Evidence from the experiments: decode was **best with few threads** (2 threads 21.6 tok/s, 4: 20.0, 6: 13.8, 8: 13.3) while prefill kept scaling (32.3 s -> 19.6 -> 15.9 -> 13.0 s). Disabling flash attention at 2 threads raised decode from about 15 to 28 tok/s.
  ONNX Runtime's 4-bit graph reached ~145 tok/s on the same machine with a shorter context (82 vs 877 tokens), so the gap is **not fully explained** - I would profile next: per-op time, thread affinity/physical cores, AVX-512/VNNI use in my GCC build,
  context-length effect, `GGML_NATIVE` flags, comparison with the official prebuilt binary.
* Lesson to say out loud: *"I measured, found the roofline assumption didn't hold for a tiny model, tuned threads/flash-attention, and listed what I'd profile next"* - that is the staff-level answer, not a made-up explanation.

**Follow-ups:** "How would you test the overhead hypothesis?" (scale model size or batch: larger model -> closer to bandwidth bound; run with `perf`/VTune; count graph nodes per token).

### Q3. How does multimodal inference work in llama.cpp, and why was prefill 13 seconds?

**Tests:** understanding of mmproj/mtmd and the cost drivers of VLMs.

**Strong answer**
* Two files: the text model and **mmproj** (vision tower + projector). `libmtmd` tokenizes the prompt around a media marker, preprocesses the picture, runs the vision encoder, and `mtmd_helper_eval_chunks` decodes text chunks and image embeddings into the KV-cache in batches.
* SmolVLM's official recipe **splits large images into 512x512 tiles** plus a global view: here 12 tiles + separator tokens = **877 prompt tokens** (my ONNX path used one tile = 82 tokens). Each tile costs a vision-encoder pass and 64 tokens of prefill -> 13 s on 8 CPU threads.
* Reduce cost: lower the max image tokens / resolution, one global tile only, crop to the region of interest (detector gate), cache embeddings for repeated images, or use a GPU back-end.
* Accuracy/latency trade-off: tiles help reading small text and fine detail; for scene-level questions one tile is often enough.

**Follow-ups:** "How would you choose tile count automatically?" (task-dependent: OCR/documents -> more tiles; scene captions -> one).

**Evidence:** [`llamacpp/README.md`](../llamacpp/README.md) table; `--image` runs in this repo.

### Q4. What does a quantized KV-cache buy you, and why does it need flash attention in llama.cpp?

**Tests:** KV-cache trade-offs and implementation awareness.

**Strong answer**
* It cuts cache memory by 2x (q8_0) or ~3.5x (q4_0) vs f16: more context or concurrent sessions in the same RAM, and less cache traffic in decode. Measured here: Q4_K_M with q8_0 cache used ~474 MB vs 514 MB RAM at 877 tokens; the speed did not improve on this small model/short context (extra dequantize work, little cache to read).
* **Flash attention** fuses the attention computation into one kernel that reads K/V blocks and can dequantize them on the fly; the unfused path expects unquantized V, hence a quantized V-cache requires it.
* Accuracy: keys are more sensitive (channel outliers) than values; q8_0 is almost free; q4_0 can hurt long-context accuracy - measure on your task. Our experiment (KIVI-style fake quantization) kept the answer identical down to 4 bits and changed it at 3 ([`09`](09_kv_cache.md)).
* When it matters: long contexts, many sessions, memory-limited devices - not a 256M model with a few hundred tokens.

**Follow-ups:** "Would you quantize the cache of image tokens differently?" (they are a large fraction of the cache in VLMs; they can be evicted/compressed more aggressively after use, with care).

### Q5. You must ship a VLM feature on an edge device. Why or why not llama.cpp rather than ONNX Runtime?

**Tests:** product-level judgement.

**Strong answer**
| Criterion | llama.cpp | ONNX Runtime |
|---|---|---|
| Scope | LLM/VLM-focused, fast-moving | general models, stable API |
| Footprint | very small, almost no dependencies, static binary (we linked fully static) | larger runtime, providers as plug-ins |
| Hardware back-ends | CPU first, Metal/CUDA/Vulkan/SYCL... | CPU, CUDA, TensorRT, DirectML, OpenVINO, NNAPI, CoreML, QNN... |
| Model format | GGUF (convert + quantize with its tools) | ONNX (export, then optimise/quantize) |
| Quantization | many weight-only formats (Q4_K, Q5, Q8...), KV-cache types | dynamic/static INT8, 4-bit MatMulNBits |
| Maintenance | C API changes often (we hit it), pin a commit | semantic versioning, long-term support |
| Typical win | single-binary LLM/VLM on CPU/Apple/GPU edge boxes | one runtime for the whole vision+language stack on diverse silicon (NPUs via providers) |
* Decide by the **silicon** (NPU/DSP vendors usually ship an ONNX/QNN/TIDL path), the **model family** (new LLM architectures land in llama.cpp first), and the **team's maintenance capacity**.
* Mitigate churn: pin versions, wrap the engine behind your own interface (as `IVisionEncoder` does here), keep an accuracy regression suite.

**Follow-ups:** "Vendor NPU only supports ONNX/QNN - what then?" (export the vision tower to the vendor toolchain, keep the decoder on CPU/GPU, measure the split).

---

# Part 2 - Compact questions (04-09)

## 04 vLLM
1. **Why does PagedAttention raise throughput?** Fixed-size cache blocks + block tables remove the waste of reserving max length per request (42 % -> 0.6 % in the repo simulation), so more requests fit in the batch.
2. **Explain continuous batching.** The scheduler re-forms the batch every decode step: finished sequences leave, waiting ones join, so the GPU never idles behind the slowest request (unlike static batching).
3. **Which metrics do you track for an LLM/VLM service?** TTFT, inter-token latency (p50/p95/p99), tokens/s per GPU, queue time, KV-cache utilisation/evictions, error rate; measure TTFT at the *client* (as `chat_with_image` does).
4. **How does prefix caching help a VLM?** Requests sharing a system prompt or the same image reuse KV blocks (reference counted, copy-on-write), skipping the expensive image prefill.
5. **vLLM or llama.cpp for my product?** Many concurrent users on GPUs -> vLLM; single user, CPU or tiny device -> llama.cpp/ORT. (Not run against a real vLLM server here - the client was tested against a mock.)

## 05 TensorRT-LLM
1. **TensorRT vs TensorRT-LLM?** TensorRT optimises general graphs; TensorRT-LLM adds LLM parts: fused/paged attention, in-flight batching, KV-cache management, multi-GPU parallelism, quantization recipes.
2. **FP8, INT4-AWQ or SmoothQuant INT8 - when?** FP8 on Hopper/Ada (simplest accuracy, halves bandwidth); INT4-AWQ for memory-bound small-batch decode; INT8 SmoothQuant for compute-bound larger batches on INT8 hardware.
3. **How is a vision-language model served?** The vision encoder runs as a separate engine; its embeddings are injected into the LLM engine as a prompt-embedding table at the image-token positions (same idea as the embedding merge in file 01).
4. **What are the operational downsides?** Engines per GPU/version/config, long builds, model-support lag, Linux/recent-GPU requirement.
5. **How would you benchmark it fairly against vLLM?** Same model/precision/prompt and output lengths, same concurrency sweep, report TTFT, inter-token latency and throughput at equal quality. (Not run here - Turing laptop GPU unsupported.)

## 06 INT8
1. **Per-tensor vs per-channel?** One scale for the whole matrix lets large rows waste range: error 4.17 % vs 1.00 % (measured here); per-channel costs one scale per output row.
2. **Why accumulate in int32?** int8 x int8 products need 16 bits and sums overflow; accumulate in int32, rescale once with `scale_w x scale_x`.
3. **What is SmoothQuant?** Divide activations by `s` and multiply weight columns by `s` (`s = max|x|^a / max|w|^(1-a)`): same output, flatter activations; error 4.06 % -> 1.10 % with an injected x60 outlier channel.
4. **Static vs dynamic activation quantization?** Static scales from calibration (fastest, needs representative data); dynamic per input (no calibration, small runtime cost).
5. **When is INT8 not faster?** No INT8 hardware/kernels, memory-bound tiny batches where dequantization dominates, or many fp32 fallback layers.

## 07 FP8
1. **E4M3 vs E5M2?** E4M3: 4 exponent / 3 mantissa bits, max 448, more precision (weights, activations); E5M2: max 57 344, more range (gradients).
2. **Why does FP8 survive outliers that break INT8?** Log-spaced levels give relative precision at every magnitude: with 40x outliers, E4M3 error stayed 2.7 % while per-tensor INT8 went to 34 % (measured).
3. **Why did per-channel INT8 beat FP8 on normal weights?** INT8 per-channel has 255 evenly spaced levels per row scaled to the row's range (0.92 % vs 2.64 %); FP8's advantage is dynamic range, not precision.
4. **Which hardware supports FP8?** Ada (sm_89), Hopper (sm_90), Blackwell; not Turing/Ampere - hence the software emulation in this repo.
5. **What is per-tensor scaling and why saturate?** Map the tensor's amax to the format max so the range is used; saturating casts avoid inf/NaN poisoning.

## 08 INT4: AWQ and GPTQ
1. **Why does 4-bit speed up decode but not prefill?** Decode is bandwidth-bound (4x fewer weight bytes); prefill is compute-bound and reuses weights across tokens (measured: q4 TTFT 0.68 s vs 0.84 s, but decode 145 vs 34 tok/s).
2. **AWQ vs GPTQ?** AWQ scales salient channels before rounding (fast, robust: 94.5 % of RTN error here); GPTQ compensates rounding errors with the inverse Hessian (slower, best: 55.2 %). Both run on the same W4A16 kernels.
3. **Why does GPTQ need many calibration samples?** `H = X^T X` must be well conditioned; with fewer samples than input columns it overfits and lost to plain rounding in the experiment (156 % of RTN error).
4. **What does group size trade?** Smaller groups -> better accuracy but more scale/zero overhead and slower kernels; 64 for this model (576 = 9 x 64).
5. **How are 4-bit weights packed?** GPTQ: 8 input channels per int32; AWQ: 8 output channels per int32 in the order 0,2,4,6,1,3,5,7 for cheap GPU unpacking (both implemented with round-trip tests).

## 09 KV-cache
1. **Compute the cache size.** `2 x layers x kv_heads x head_dim x tokens x bytes`: 23 040 B/token in fp16 for SmolVLM-256M, i.e. 90 MB at 4096 tokens; GQA (3 KV heads for 9 query heads) makes it 3x smaller.
2. **How does paging help?** Blocks of 16 tokens with block tables: waste 0.6 % vs 42 % for reserve-max-length (simulated); blocks are shareable (prefix caching, -26 % blocks in the simulation).
3. **Why quantize keys per-channel and values per-token?** Keys have a few outlier channels; values do not, and per-token scales are easy to compute as tokens arrive (KIVI recipe).
4. **What happens at low bits?** Measured: 8/6/4-bit cache kept the answer identical; 3-bit diverged at token 3 - always validate on your task.
5. **Cache eviction strategies?** Sliding window with attention sinks, heavy-hitter eviction (H2O), dropping/compressing image tokens after use, CPU offload - each trades memory for possible information loss.

---

# Part 3 - Five staff-level prompts to prepare (stories, not trivia)

1. **A technical decision with trade-offs:** "I chose uint8/4-bit weights over fp32 for edge decode" - alternatives, data, risks, outcome (use the tables above).
2. **Debugging under uncertainty:** the llama.cpp decode-speed investigation (roofline expectation -> measurement -> threads/flash-attention experiments -> open hypotheses).
3. **Influence without authority:** getting a team to adopt a benchmark protocol (warm-up, p95, golden set) before comparing runtimes.
4. **Mentoring/scale:** how you would onboard others with the per-runtime guides and the self-checking tests in this repo.
5. **A failure and what changed:** e.g. GPTQ losing to plain rounding with too few calibration samples, or the INT8 graph that could not run on the CPU provider - what you added (warnings, hints, tests).
