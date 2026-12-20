# Hardware Foundations for Edge AI / Machine Vision / VLM Deployment

Target roles (Europe, Jan 2027): Staff Machine Vision Researcher · Senior Machine Vision Architect · VLM Engineer · Staff VLM Engineer · Edge AI Inference Engineer.

**25 questions, 5 categories, 5 questions each.** Within each category the questions go from basic (Q1) to intermediate/deployment level (Q5).
The categories also build on each other: silicon -> memory -> numerics -> sensor/camera pipeline -> deployment.

---

## How to use this file on ANY device (portable template)

1. Copy this `.md` to the target device (Jetson, Raspberry Pi, Ambarella CV, Qualcomm/NXP/TI board, laptop, ...).
2. Fill the **Device Profile** below (run the commands listed).
3. For each question fill `My answer` (theory, in your own words), `On this device` (measured/observed facts) and tick the status.
4. A question is "done" only when you can state: **trade-off -> one number -> failure mode -> how to validate** (staff-level answer pattern).

Status legend: `[ ]` not started · `[~]` partial · `[x]` can answer without notes.

### Device Profile (fill per device)

| Field | Value | How to get it |
|---|---|---|
| Device / board name | | |
| SoC vendor + part number | | `cat /proc/device-tree/model` (Linux) · `systeminfo` (Win) |
| CPU (arch, cores, max GHz, ISA ext: NEON/SVE/AVX2/AVX-512/AMX) | | `lscpu` · `Get-CimInstance Win32_Processor` |
| GPU (name, SM/CU count, arch gen) | | `nvidia-smi -q` · `tegrastats` · `clinfo` · `vulkaninfo --summary` |
| NPU / DSP / DLA / CVflow (name, TOPS, precision supported) | | vendor datasheet / SDK docs |
| ISP / video codec blocks | | datasheet · `v4l2-ctl --list-devices` |
| RAM type + size + bus width + peak BW (GB/s) | | `free -h` · `dmidecode -t memory` · datasheet |
| Storage (eMMC/UFS/NVMe/SD) + measured seq. read | | `lsblk` · `dd` / `fio` |
| OS / kernel / driver / BSP version | | `uname -a` · `cat /etc/os-release` |
| Accelerator SW stack (CUDA/TensorRT/OpenVINO/QNN/SNPE/Vitis-AI/CVflow toolchain/ONNX Runtime EP) | | `nvcc --version` · `pip list` |
| Power modes (W) / TDP / thermal limit (°C) | | `nvpmodel -q` · `powercfg` · datasheet |
| Camera interface (MIPI CSI lanes, USB3, GigE/PoE, GMSL) + sensor model | | `media-ctl -p` · `v4l2-ctl --all` |
| Safety / compliance target (ISO 26262, IEC 61508, CE, none) | | project requirement |

---

# Category 1 - Compute Silicon & SoC Architecture

### Q1. (Basic) What blocks does a typical edge SoC contain, and what is each good at?
Cover: CPU, GPU, NPU/TPU/DLA, DSP, ISP, video codec, DMA, memory controller, interconnect (NoC).
- **My answer:**
- **On this device:** (list the blocks that exist + their TOPS / GFLOPS)
- Status: `[ ]`

### Q2. (Basic) CPU vs GPU vs NPU vs DSP vs FPGA: for a CNN/ViT workload, which would you choose and why?
Cover: SIMD/NEON, massively-parallel SIMT, systolic arrays / MAC arrays, fixed-function vs programmable, flexibility vs perf/W.
- **My answer:**
- **On this device:** (which units can actually run my model? which ops fall back to CPU?)
- Status: `[ ]`

### Q3. (Basic-Intermediate) What does "X TOPS" on a datasheet really mean, and why is it a poor predictor of FPS?
Cover: MACs vs OPs (1 MAC = 2 OPs), precision (INT8 vs INT4 vs sparse TOPS), peak vs sustained, utilization, clock/voltage, unsupported ops, memory-bound layers.
- **My answer:**
- **On this device:** (advertised TOPS = ___ ; measured ResNet-50/YOLO FPS = ___ ; implied utilization = ___ %)
- Status: `[ ]`

### Q4. (Intermediate) Explain the GPU execution model (SM, warp, thread block, tensor core) and the NPU execution model (MAC array, scratchpad, DMA). How does each affect how you shape a model?
Cover: occupancy, warp divergence, tile sizes / channel alignment (multiples of 8/16/32), operator fusion, static shapes, batch=1 edge reality.
- **My answer:**
- **On this device:** (SM/MAC-array size, preferred channel multiple, supported tensor layouts NCHW/NHWC)
- Status: `[ ]`

### Q5. (Intermediate) Heterogeneous scheduling: how would you split a VLM (vision encoder + projector + LLM decoder) across CPU / GPU / NPU on one SoC, and what are the hand-off costs?
Cover: NPU-friendly static-shape ViT/conv vs dynamic LLM decode, KV-cache residency, fallback ops, sync/copy overhead, zero-copy buffers, pipelining frames.
- **My answer:**
- **On this device:** (placement table: component -> unit -> latency ms)
- Status: `[ ]`

---

# Category 2 - Memory, Bandwidth & Storage

### Q6. (Basic) Describe the memory hierarchy on an edge device (registers -> SRAM/cache -> DRAM -> storage) with rough sizes, latencies and bandwidths.
- **My answer:**
- **On this device:** (L1/L2/L3 sizes, on-chip SRAM/scratchpad, DRAM type/size, storage type)
- Status: `[ ]`

### Q7. (Basic-Intermediate) Unified memory (Jetson, Apple, most mobile SoCs) vs discrete GPU VRAM over PCIe: what changes for deployment?
Cover: zero-copy, CPU/GPU contention for the same bandwidth, pinned memory, cache coherency, OOM behaviour (no swap), carve-outs / CMA.
- **My answer:**
- **On this device:** (total RAM shared? how much is available to the accelerator? `free -h`, `tegrastats`)
- Status: `[ ]`

### Q8. (Intermediate) Compute-bound vs memory-bound: explain the roofline model and place conv layers, attention, and LLM decode on it.
Cover: arithmetic intensity (FLOPs/byte), ridge point, why batch=1 LLM decode is bandwidth-bound, why prefill/ViT are compute-bound.
- **My answer:**
- **On this device:** (peak compute = ___ ; peak BW = ___ GB/s ; ridge point = ___ FLOPs/byte)
- Status: `[ ]`

### Q9. (Intermediate) Estimate the memory footprint and the decode speed ceiling of a 2B-parameter VLM at FP16, INT8 and INT4 on a 51 GB/s LPDDR5 device.
Cover: weights = params x bytes, KV-cache = 2 x layers x kv_heads x head_dim x seq x bytes, activations, vision-token count, tokens/s upper bound ~ BW / bytes-read-per-token.
- **My answer:** (show the arithmetic)
- **On this device:** (estimated vs measured tokens/s)
- Status: `[ ]`

### Q10. (Intermediate) Which memory optimizations matter most on-device: tiling, layer fusion, in-place buffers, KV-cache quantization/paging, model mmap, weight streaming from flash?
Cover: peak activation memory, buffer reuse / memory planner, cold-start load time from eMMC/UFS/NVMe, page-cache effects, memory-mapped weights, fragmentation.
- **My answer:**
- **On this device:** (cold start = ___ s ; warm start = ___ s ; peak RSS = ___ MB)
- Status: `[ ]`

---

# Category 3 - Numerics, Precision & Quantization on Hardware

### Q11. (Basic) Compare FP32, FP16, BF16, FP8 (E4M3/E5M2), INT8, INT4: range, precision, size, and typical hardware support.
- **My answer:**
- **On this device:** (supported precisions per unit: CPU / GPU / NPU)
- Status: `[ ]`

### Q12. (Basic-Intermediate) PTQ vs QAT; per-tensor vs per-channel; symmetric vs asymmetric; static vs dynamic quantization. When do you pick which?
Cover: calibration data selection, zero-point, scale, why activations are harder than weights, why NPUs often require per-tensor activations + per-channel weights.
- **My answer:**
- **On this device:** (what quantization scheme does the NPU toolchain require?)
- Status: `[ ]`

### Q13. (Intermediate) Why can a quantized model be *slower* or *wrong* on a given accelerator? Name at least five causes.
Cover: unsupported op -> CPU fallback, Q/DQ ping-pong, requantize overhead, outlier channels in ViT/LLM (LayerNorm, softmax, GELU), saturation, layout transposes, dynamic shapes.
- **My answer:**
- **On this device:** (ops that fell back = ___ ; FP32 vs INT8 accuracy delta = ___ ; latency delta = ___)
- Status: `[ ]`

### Q14. (Intermediate) LLM/VLM-specific low-bit methods: weight-only INT4 (AWQ/GPTQ/GGUF K-quants), W8A8 (SmoothQuant), FP8, KV-cache INT8/FP8. What does the hardware need to support for each to give a real speed-up?
Cover: dequantize-on-the-fly kernels, tensor-core support (Ada/Hopper for FP8), group size, memory-bound benefit vs compute-bound benefit.
- **My answer:**
- **On this device:** (which of these formats run natively? which only save memory?)
- Status: `[ ]`

### Q15. (Intermediate) How do you validate accuracy after quantization for a machine-vision product (not just top-1)?
Cover: task metrics (mAP, mIoU, OKS, OCR CER, VQA accuracy), per-layer sensitivity / SQNR, golden-set regression, edge-case slices (night, glare, small objects), drift between host emulation and on-device results, bit-exactness.
- **My answer:**
- **On this device:** (host-vs-device output diff = ___ ; metric before/after = ___)
- Status: `[ ]`

---

# Category 4 - Sensors, Camera & Vision I/O Pipeline

### Q16. (Basic) Describe the path of a photon to a tensor: sensor -> MIPI CSI-2 -> ISP -> DMA -> memory -> preprocessing -> model.
Cover: Bayer RAW, demosaic, AWB/AE/AF, denoise, tone mapping/HDR, YUV (NV12) vs RGB, resolution/fps/bit-depth bandwidth.
- **My answer:**
- **On this device:** (sensor = ___ ; resolution/fps = ___ ; pixel format = ___ ; ISP present? ___)
- Status: `[ ]`

### Q17. (Basic-Intermediate) Rolling vs global shutter, sensor size, pixel size, dynamic range, lens FoV and focal length: how do these choices change model requirements?
Cover: motion artifacts, low-light SNR, HDR/LFM flicker, distortion & calibration (intrinsics), field of view -> object pixel size -> input resolution.
- **My answer:**
- **On this device:** (sensor specs; minimum object size in pixels needed by the model)
- Status: `[ ]`

### Q18. (Intermediate) Camera interfaces and their trade-offs: MIPI CSI-2, USB3 Vision/UVC, GigE/PoE (GenICam), GMSL/FPD-Link, SLVS-EC. Which one for a robot, a factory line, a car, a retail camera?
Cover: bandwidth (compute raw 4K30 10-bit data rate), cable length, latency, power over cable, synchronization/trigger, multi-camera.
- **My answer:** (show the bandwidth calculation)
- **On this device:** (available interfaces + max number of cameras)
- Status: `[ ]`

### Q19. (Intermediate) Where should preprocessing (resize, color convert, normalize, letterbox, tiling) run, and why does it often become the bottleneck?
Cover: ISP scaler vs GPU (NPP/VPI/OpenCV-CUDA) vs CPU, hardware JPEG/H.264/H.265 decode, zero-copy from camera to accelerator (DMA-BUF, NvBufSurface), fusing normalization into the first conv, image-token count for VLMs (tiling/resolution).
- **My answer:**
- **On this device:** (preprocess ms = ___ ; inference ms = ___ ; postprocess ms = ___)
- Status: `[ ]`

### Q20. (Intermediate) Design a multi-camera real-time pipeline (e.g. 4 x 1080p30): buffering, batching, synchronization, frame drops, and end-to-end latency budget.
Cover: hardware timestamps / PTP, ring buffers, back-pressure policy (drop-oldest vs block), batching vs latency, glass-to-glass latency, GStreamer / DeepStream-style graphs, pipelining stages across engines.
- **My answer:** (draw the block diagram + latency budget)
- **On this device:** (max sustained streams = ___ ; p50/p99 latency = ___)
- Status: `[ ]`

---

# Category 5 - Deployment, Runtime, Power & Production (incl. EU context)

### Q21. (Basic) Walk through the deployment toolchain: PyTorch -> ONNX -> vendor compiler/runtime -> on-device. What can go wrong at each step?
Cover: export (opset, dynamic axes, unsupported ops), graph optimization, conversion (TensorRT / OpenVINO / QNN / TFLite / vendor CV compiler), engine/plan files are device- and version-specific, runtime APIs (ONNX Runtime EPs, TensorRT, llama.cpp, ExecuTorch).
- **My answer:**
- **On this device:** (toolchain + versions that actually work; the exact command sequence)
- Status: `[ ]`

### Q22. (Basic-Intermediate) How do you correctly benchmark on-device latency and throughput?
Cover: warm-up, steady state vs cold, percentiles (p50/p95/p99), batch=1, GPU/NPU sync, clocks locked (`jetson_clocks`, governors), include pre/post, TTFT vs TPOT vs tokens/s for VLMs, profiler tools (Nsight, `trtexec`, perf, vendor profiler).
- **My answer:**
- **On this device:** (benchmark command + results table)
- Status: `[ ]`

### Q23. (Intermediate) Power and thermal: how do TDP, power modes, DVFS and thermal throttling change your results, and how do you design for it?
Cover: perf/W (FPS/W, tokens/J), sustained vs burst, enclosure/ambient temperature, fanless designs, throttling signatures (latency drift), measuring power (INA sensors, external meter), duty-cycling / wake-on-motion.
- **My answer:**
- **On this device:** (idle W = ___ ; load W = ___ ; time-to-throttle = ___ min ; FPS/W = ___)
- Status: `[ ]`

### Q24. (Intermediate) Production concerns: OTA model updates, model/weights versioning, rollback, containerization (Docker/Yocto/Balena), watchdogs, fleet monitoring, drift detection. What is your update strategy for 10,000 devices?
Cover: A/B partitions, signed artifacts, delta updates, canary rollout, on-device logging without PII, offline operation, reproducible builds, SBOM.
- **My answer:**
- **On this device:** (OS image method, update mechanism available)
- Status: `[ ]`

### Q25. (Intermediate) Europe-specific constraints: GDPR / on-device privacy, EU AI Act risk classes, CE marking, and functional safety (ISO 26262 / ASIL, IEC 61508, SOTIF ISO 21448). How do they influence hardware and deployment choices?
Cover: why edge processing helps GDPR (no raw video leaves device), data minimisation and anonymisation (face blurring), high-risk AI obligations (logging, human oversight, robustness), automotive/industrial safety (ECC memory, lockstep cores, safety islands, deterministic latency, certified toolchains), supply-chain and long-term availability (NXP, Infineon, STMicro, Renesas, Qualcomm, Ambarella, NVIDIA, Hailo, Axelera).
- **My answer:**
- **On this device:** (ECC? secure boot? TEE? safety-certified variant available?)
- Status: `[ ]`

---

## Quick self-check (answer in 30 seconds each, no notes)

- [ ] Convert TOPS -> MACs/s and estimate the theoretical FPS of a 4 GFLOP model.
- [ ] Compute decode tokens/s ceiling from memory bandwidth and model size.
- [ ] Compute raw camera bandwidth: W x H x bits x fps.
- [ ] Name three reasons an NPU model silently falls back to CPU.
- [ ] Name the first three things you check when FPS drops after 10 minutes (thermal, clocks, memory pressure).

## Suggested next steps

1. Fill the Device Profile for each board you own (laptop CPU, Jetson, Raspberry Pi/Hailo, Ambarella, etc.).
2. Answer Category 1-2 first (foundation), then 3 (numerics), 4 (vision I/O), 5 (deployment).
3. Back each answer with one measured number from this repo's benchmarks (see [`../docs/INTERVIEW_QUESTIONS.md`](../docs/INTERVIEW_QUESTIONS.md)).
4. Next file to create: per-device deep dives (Jetson Orin, Ambarella CV7x, Qualcomm QCS/Hexagon, Hailo-8/10, Intel OpenVINO).
