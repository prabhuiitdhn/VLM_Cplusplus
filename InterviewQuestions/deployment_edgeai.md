# Deploying ANY Deep Learning Model on the Edge - Interview Foundations

Companion to [`Hardware_introduction.md`](Hardware_introduction.md) (hardware first, this file = the model/software side).
Target roles (Europe, Jan 2027): Staff Machine Vision Researcher · Senior Machine Vision Architect · VLM Engineer · Staff VLM Engineer · Edge AI Inference Engineer.

**25 questions, 5 categories, 5 questions each**, basic (Q1) -> intermediate/deployment (Q5) inside each category.
The answers are model-agnostic: the same checklist applies to a CNN detector, a ViT, a segmentation net, a diffusion model or a VLM.

## The one mental model to carry into every interview

```
Model (PyTorch) -> Optimize (quantize/prune/distill) -> Export (ONNX/TFLite/...) -> Compile (vendor/TensorRT/OpenVINO)
   -> Runtime on device -> Pipeline (pre/post, camera) -> Validate (accuracy + latency + power) -> Ship & monitor (OTA, drift)
```

**Staff-level answer pattern:** state the *trade-off* -> give *one measured number* -> name the *failure mode* -> say how you *validate*.
**Golden questions to ask yourself for any model:** What is the latency/accuracy/power/memory budget? What is the bottleneck (compute, memory, pre/post, I/O)? Which ops are unsupported? What is the fallback?

## How to use this file on ANY device (portable template)

1. Copy this `.md` to the target machine/board.
2. Fill the **Project Profile** once per model + device pair.
3. For each question fill `My answer` (theory), `Evidence` (a number/log/command from a real run), and the status.

Status legend: `[ ]` not started · `[~]` partial · `[x]` can answer without notes.

### Project Profile (fill per model x device)

| Field | Value |
|---|---|
| Model (name, task, input size, params, GFLOPs/GMACs) | |
| Framework + version (PyTorch/TF/JAX) | |
| Target device + accelerator | |
| Runtime + version (ONNX Runtime EP / TensorRT / OpenVINO / TFLite / QNN / vendor SDK / llama.cpp) | |
| Precision deployed (FP32/FP16/INT8/INT4) | |
| Requirements: latency (p95) / FPS / power (W) / memory (MB) / accuracy floor | |
| Measured: latency p50/p95/p99 · FPS · W · peak RAM · accuracy | |
| Biggest bottleneck found | |
| Ops that fell back to CPU | |

---

# Category 1 - Model Characteristics That Decide Deployability

### Q1. (Basic) Params, FLOPs/MACs, activation memory, latency: how are they related and which one do you trust?
Cover: params -> weight memory; MACs -> compute; activations -> peak RAM; why FLOPs != latency (memory-bound ops, depthwise convs, reshapes, attention); always measure on target.
- **My answer:**
- **Evidence:** (model A: __ M params, __ GMACs, __ ms on device; model B: ... -> which was faster and why)
- Status: `[ ]`

### Q2. (Basic) What makes an architecture "edge-friendly"? Compare ResNet / MobileNet / EfficientNet / YOLO / RepVGG / MobileViT / ViT / Swin on edge hardware.
Cover: depthwise vs dense conv, re-parameterization (RepVGG), SE/Swish/GELU cost, large kernels, windowed vs global attention, operator support, NPU preference for plain conv + ReLU.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q3. (Basic-Intermediate) Static vs dynamic shapes, batch size, and input resolution: how do they affect compilation, memory and latency?
Cover: static-shape NPUs, optimization profiles (min/opt/max), padding/letterbox, resolution vs accuracy vs small-object recall, batch=1 edge reality, dynamic control flow / NMS / loops that break compilers.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q4. (Intermediate) Break any model into stages (preprocess -> backbone -> neck -> head -> postprocess). Which stage is usually the surprise bottleneck on the edge?
Cover: NMS and decoding on CPU, resize/color convert, tokenization, image-token count in VLMs, attention at high resolution, memory copies between engines.
- **My answer:**
- **Evidence:** (per-stage latency table)
- Status: `[ ]`

### Q5. (Intermediate) Given a new model and a target device, how do you decide *in one hour* whether it is feasible? (back-of-envelope feasibility)
Cover: weights size vs RAM, GMACs x fps vs sustained TOPS x utilization (30-60 %), bytes moved per inference vs memory BW, unsupported-op scan of the ONNX graph, power budget. Know the formulas, state the assumptions.
- **My answer:** (worked example with numbers)
- **Evidence:**
- Status: `[ ]`

---

# Category 2 - Model Optimization (Making It Smaller, Faster, Cheaper)

### Q6. (Basic) List the optimization levers in the order you would apply them, and the typical gain/risk of each.
Cover: pick a smaller architecture -> resolution/input tuning -> graph fusion (Conv+BN+ReLU) -> FP16 -> INT8 PTQ -> QAT -> pruning/sparsity -> distillation -> NAS. Cheap and low-risk first.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q7. (Basic-Intermediate) Quantization in one page: PTQ vs QAT, per-tensor vs per-channel, symmetric vs asymmetric, calibration. How do you choose and how big is the typical loss?
Cover: scale/zero-point math, calibration set quality (representative, ~100-1000 images), observers (min-max, percentile, entropy/KL), sensitive layers kept in FP16, fake-quant in QAT.
- **My answer:** (write q = round(x/s) + z and dequant)
- **Evidence:** (FP32 vs INT8 accuracy and latency)
- Status: `[ ]`

### Q8. (Intermediate) Pruning and sparsity: structured vs unstructured vs N:M (2:4). When do they actually speed up inference on edge hardware?
Cover: unstructured sparsity gives size not speed unless the hardware/kernels exploit it; channel pruning shrinks dense tensors (real speed-up); 2:4 sparse tensor cores; fine-tuning after pruning; interaction with quantization.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q9. (Intermediate) Knowledge distillation and training-for-deployment: how do you get a big-model-quality result from a tiny model, and what do you change in training to make deployment easier?
Cover: teacher-student (logit/feature distillation), augmentations matching the camera domain, quantization-friendly activations (ReLU6/HardSwish vs SiLU/GELU), avoiding unsupported ops, outlier-suppressing training, export-aware model code.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q10. (Intermediate) Graph-level optimizations done by compilers: constant folding, operator fusion, layout transforms, kernel auto-tuning, memory planning. What does each buy you and when does it break?
Cover: Conv+BN folding, attention fusion (FlashAttention-style), NCHW<->NHWC, tactic selection/timing cache, fusion blocked by unsupported ops or dynamic shapes, how to inspect the optimized graph (Netron, `trtexec --verbose`, ORT optimized model dump).
- **My answer:**
- **Evidence:**
- Status: `[ ]`

---

# Category 3 - Export, Formats & Compilation

### Q11. (Basic) Explain the model formats and who consumes them: PyTorch `.pt`, TorchScript/`torch.export`, ONNX, TFLite, OpenVINO IR, TensorRT engine/plan, CoreML, GGUF, vendor binaries.
Cover: framework-neutral interchange (ONNX) vs hardware-specific compiled artifacts (engine, `.dlc`, `.hef`, CVflow binary) that are NOT portable across device/driver/SDK versions.
- **My answer:**
- **Evidence:** (formats used in my project and why)
- Status: `[ ]`

### Q12. (Basic-Intermediate) Walk through exporting a PyTorch model to ONNX correctly. What are the common export failures?
Cover: `eval()` mode, opset version, dynamic axes, tracing vs scripting, control-flow and Python-side logic baked in, unsupported ops, custom ops/plugins, `onnx.checker`, `onnxsim`, numerical parity test vs PyTorch (max abs diff).
- **My answer:**
- **Evidence:** (command + parity check result)
- Status: `[ ]`

### Q13. (Intermediate) A layer is unsupported by the target compiler/NPU. List your options in order.
Cover: rewrite with supported ops, change the model (retrain), custom plugin/kernel, split the graph and run that part on CPU/GPU (partitioning cost: copies + sync), approximate op, upgrade SDK. Know how to find the unsupported ops (compiler log, op support matrix).
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q14. (Intermediate) Compare the main runtimes and their execution-provider/delegate model: ONNX Runtime, TensorRT, OpenVINO, TFLite/LiteRT, ExecuTorch, QNN/SNPE, TVM, llama.cpp. How do you pick one?
Cover: vendor lock-in vs portability, op coverage, quantization support, accelerator access, binary size, ease of C++ integration, licensing, long-term support, community; fallback behaviour when EP rejects nodes.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q15. (Intermediate) How do you build a reproducible compile pipeline (CI) so a model becomes a device-ready artifact every time?
Cover: pinned SDK/driver/container versions, calibration data versioning, deterministic seeds, engine build on target or matching device, timing-cache, artifact naming (model hash + SDK + device), automated parity + latency gate before release.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

---

# Category 4 - Runtime & Performance Engineering

### Q16. (Basic) How do you measure inference performance properly, and which metrics matter?
Cover: warm-up, steady-state, p50/p95/p99 not just mean, batch=1, sync before stopping timer, locked clocks, end-to-end vs model-only, throughput vs latency, energy per inference; for generative models TTFT / TPOT / tokens/s.
- **My answer:**
- **Evidence:** (benchmark script + table)
- Status: `[ ]`

### Q17. (Basic-Intermediate) Latency vs throughput: batching, streams, multi-threading, async inference. How do you pick for a real-time camera app?
Cover: batch=1 for latency, small batches / multi-stream for throughput, CPU thread count and affinity (big.LITTLE), CUDA streams / async queues, double-buffering, pipelined stages, queue back-pressure and frame-drop policy.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q18. (Intermediate) Profile a slow model: what is your debugging flow from "it is 3x slower than expected" to a fix?
Cover: check clocks/thermal -> confirm accelerator is used (not CPU fallback) -> per-layer profile (`trtexec --dumpProfile`, ORT profiling, Nsight, vendor profiler) -> memory-bound vs compute-bound -> copies/layout transposes -> pre/post -> fix and re-measure. Name the tools you know.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q19. (Intermediate) Memory management at runtime: peak RAM, memory arenas, buffer reuse, zero-copy, pinned memory, model loading time, fragmentation, leaks over 24 h.
Cover: why edge OOM kills the process (no swap), memory pool config in runtimes, mmap weights, shared buffers between camera/ISP/accelerator, long-run soak testing with RSS tracking.
- **My answer:**
- **Evidence:** (RSS over time chart / numbers)
- Status: `[ ]`

### Q20. (Intermediate) Why write the inference application in C++ (vs Python), and what does a production-grade edge inference app look like?
Cover: GIL/overhead, deterministic latency, startup time, binary size, cross-compilation (toolchain files, sysroot), thread-safe runtime sessions, RAII for buffers, error handling and watchdogs, clean separation: capture -> preprocess -> infer -> postprocess -> sink, config-driven models, unit tests with mocks.
- **My answer:**
- **Evidence:** (point to your own C++ code in this repo)
- Status: `[ ]`

---

# Category 5 - Validation, Production, Security & Compliance

### Q21. (Basic) How do you prove the deployed model is as accurate as the trained one?
Cover: golden dataset + task metric (mAP, mIoU, CER, VQA acc), output parity PyTorch -> ONNX -> compiled -> device (cosine similarity / max diff / bit-exactness), per-layer SQNR to locate the divergence, slice analysis (night, blur, small objects), regression gates in CI.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q22. (Basic-Intermediate) Which things break in the field that never broke in the lab (domain shift, sensor/ISP changes, lighting, thermal, firmware)? How do you detect and handle them?
Cover: data drift & concept drift, confidence/entropy monitoring, out-of-distribution detection, shadow mode, on-device sampling of hard examples (privacy-safe), A/B model rollout, fallback to a simpler model/rule.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q23. (Intermediate) Update, rollback and fleet operations: how do you ship a new model to 10,000 devices safely?
Cover: signed model artifacts, A/B slots, delta updates, canary %, automatic rollback on health regression, model registry + versioning, compatibility matrix (model x runtime x firmware), remote logging/metrics (latency, temperature, crash rate), offline-first behaviour.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q24. (Intermediate) Security of an edge model: model theft, tampering, adversarial inputs, privacy. What protections are realistic?
Cover: encrypted weights + secure boot + TEE/secure enclave, integrity checks, license/obfuscation limits, input validation, adversarial robustness testing, on-device processing for privacy, no raw video upload, SBOM and CVE tracking of runtime libraries.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

### Q25. (Intermediate) Europe-specific: GDPR, EU AI Act (risk classes, high-risk obligations), CE marking, functional safety (ISO 26262, IEC 61508, SOTIF), and cost/supply-chain. How do they change your deployment design?
Cover: data minimisation and anonymisation (face/plate blurring), logging + human oversight + documentation for high-risk systems, model cards / traceability (dataset, version, metrics), deterministic latency and safety monitors, certified toolchains and safety islands, long-term chip availability, BOM cost per unit at volume.
- **My answer:**
- **Evidence:**
- Status: `[ ]`

---

## 60-second answers to rehearse (no notes)

- [ ] "FLOPs are low but latency is high - why?" (memory-bound, unsupported ops, fallbacks, layout, small kernels).
- [ ] "INT8 model lost 5 mAP - what do you do?" (calibration data, per-channel, sensitive layers FP16, QAT, check outlier layers).
- [ ] "ONNX export works but accuracy differs" (eval mode, preprocessing mismatch, opset/op semantics, parity check layer by layer).
- [ ] "FPS drops after 10 minutes" (thermal throttling, clock governor, memory pressure, queue buildup).
- [ ] "Model runs on the dev PC GPU but not on the device" (op support, precision, memory, SDK/driver versions, compiled artifact mismatch).
- [ ] "How would you deploy a VLM on 8 GB of shared memory?" (INT4 weights, KV-cache budget, image-token reduction, vision encoder on NPU, streaming decode).

## Suggested next steps

1. Pick two models you know well (one CNN detector, one ViT/VLM) and fill the Project Profile for each on one real device.
2. Answer Category 1 and 4 with measured numbers first; they are asked in nearly every interview.
3. Reuse evidence from this repo ([`../docs/INTERVIEW_QUESTIONS.md`](../docs/INTERVIEW_QUESTIONS.md), ONNX Runtime / TensorRT / llama.cpp docs) to back each answer.
