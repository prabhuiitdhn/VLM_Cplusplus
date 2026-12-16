# 02 - TensorRT: compiling the vision encoder for an NVIDIA GPU

**30-second answer:** *TensorRT turns an ONNX graph into a GPU-specific engine: it fuses layers, picks the fastest kernels for the exact GPU, and can run in FP16 or
INT8 (with calibration). I wrote the C++ builder, an INT8 calibrator and a runner that uses the TensorRT 10 API; it plugs into the same pipeline as ONNX Runtime.*

> **Honest status:** the code compiles cleanly against the TensorRT 10.13 + CUDA 12.8 headers but has **not been linked or run** (NVIDIA SDKs not installed on
> the author's PC). Describe it as "implemented and compile-checked", not as measured. Setup: [`tensorrt/README.md`](../tensorrt/README.md).

## 1. Concept

* **Build time (slow, once):** parse ONNX -> optimise -> *auto-tune* kernels on the real GPU -> serialise an **engine** file (`.engine`). An engine is tied to the
  GPU model and the TensorRT version.
* **Run time (fast):** deserialise the engine, create an **execution context**, bind device pointers, `enqueueV3(stream)`.
* **Precision:** FP32 (baseline), FP16 (Tensor Cores, almost free accuracy), INT8 (needs scales). INT8 *calibration* feeds typical inputs and chooses activation
  scales (entropy method here). FP8 needs Ada/Hopper and is not available on Turing.
* **Shapes:** *optimization profiles* give min/opt/max for dynamic dimensions. Here every shape is fixed (1x1x3x512x512), the simplest and fastest case.

## 2. How it works here

| Step | Code ([`inference_c++_02_tensorrt.cpp`](../src/apps/inference_c++_02_tensorrt.cpp)) |
|---|---|
| Parse ONNX into a network | `build_engine()`: `createNetworkV2(0)` + `nvonnxparser` |
| Fixed shapes | `fixed_dims()` + one optimization profile (min=opt=max) |
| FP16 / INT8 flags | `BuilderFlag::kFP16`, `kINT8` (FP16 stays on as a fallback for layers that cannot do INT8) |
| Calibration | `ImageCalibrator` (`IInt8EntropyCalibrator2`): copies real preprocessed pictures to the GPU, caches scales in `<engine>.calib` |
| Run | `TrtVisionEncoder::encode()`: `setInputShape`, `setTensorAddress`, async copy, `enqueueV3`, copy back, `cudaStreamSynchronize` |
| Plug-in design | implements `IVisionEncoder`, so `VlmPipeline` runs unchanged (TensorRT encoder + ONNX Runtime decoder) |
| Self-check | prints ORT-vs-TRT latency and the cosine similarity of the two feature tensors |

## 3. Run (needs the SDKs)

```powershell
.\tensorrt\build_tensorrt.bat C:\TensorRT-10.13.3.9
.\tensorrt\run_tensorrt.bat C:\TensorRT-10.13.3.9 --image input_images\image_1.jpg --precision fp16
.\tensorrt\run_tensorrt.bat C:\TensorRT-10.13.3.9 --precision int8 --calib-dir C:\typical_pictures
```

## 4. What to expect (not measured here)

FP16 features should match ONNX Runtime with cosine similarity about 0.9999; INT8 about 0.99 with good calibration data. Speed-up over CPU ORT depends on the GPU;
for a small vision transformer expect a large factor, but always report your own numbers.

## 5. Trade-offs

* **Pros:** best latency on NVIDIA GPUs, FP16/INT8 Tensor Core use, kernel fusion, CUDA graphs, plugin system for custom ops.
* **Cons:** NVIDIA only; engines are not portable between GPUs/TensorRT versions; long build step; unsupported operators need plugins; INT8 needs representative data.
* **Alternatives:** the ONNX Runtime TensorRT execution provider (less code, less control), `trtexec` for quick experiments.

## 6. Interview questions

**What does TensorRT do to a model?** Constant folding, layer/tensor fusion (conv+bias+activation), precision selection, kernel auto-tuning on the target GPU and memory
planning; the result is a serialised engine.

**Why is an engine not portable?** Kernel choices are benchmarked on the specific GPU architecture and use that TensorRT version's kernels; so rebuild per GPU model and version.

**How does INT8 calibration work?** Run representative inputs, collect activation histograms per tensor, choose the clipping threshold that minimises KL divergence
(entropy calibrator), derive scales. Poor or tiny calibration sets give bad accuracy. Newer TensorRT prefers *explicit* quantization (Q/DQ nodes from QAT/ModelOpt)
and deprecates these implicit calibrators.

**PTQ vs QAT?** PTQ calibrates a trained model (fast, small accuracy loss); QAT trains with fake-quant nodes (better accuracy at low precision, costs training).

**What are optimization profiles?** Ranges for dynamic dimensions; the engine is tuned for the `opt` shape and valid between `min` and `max`.

**What is `enqueueV3` and why a stream?** It launches the work asynchronously on a CUDA stream; copies and compute on the same stream are ordered, and several streams can
overlap work. We synchronise only when we need the output.

**How would you speed up the data path?** Pinned (page-locked) host buffers for faster async copies, preprocessing on the GPU, double-buffering across frames, CUDA graphs.

**Dynamic or static shapes?** Static is faster and simpler; use dynamic shapes only when inputs vary (different batch sizes or resolutions).

## 7. Problems / design decisions

* The mask input is `bool`; the TensorRT binding needs a 1-byte device buffer filled with ones.
* Calibration images define quality: the program warns when only a synthetic picture is available.
* Written for TensorRT 10; TensorRT 11 removes/changes older APIs (the open-source `main` branch is already 11), so the version matters.
* Host buffers here are pageable; pinned memory is a known improvement.

## 8. Say it in 30 seconds

"I export the vision tower to ONNX, build an FP16 or INT8 TensorRT engine with a fixed 512x512 profile and an entropy calibrator fed with real images, run it through
enqueueV3 on one stream, and verify against ORT with cosine similarity. The decoder stays on ORT; LLM-grade serving would be TensorRT-LLM."
