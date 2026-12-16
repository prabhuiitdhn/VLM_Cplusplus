# TensorRT sub-project (inference way 02)

Runs the SmolVLM **vision encoder on TensorRT** (FP32 / FP16 / INT8 with calibration) and the language decoder on ONNX Runtime,
from `src/apps/inference_c++_02_tensorrt.cpp`. It prints the TensorRT-vs-ONNX-Runtime latency and a numerical-agreement check.
It is **completely separate** from the main build (own folder `tensorrt/`, own build folder `build-tensorrt/`).

> **Status:** the program compiles cleanly against the TensorRT 10.13 and CUDA 12.8 headers (checked with the same compiler as the
> main build). It has **not been linked or run**, because that needs NVIDIA's libraries (not freely downloadable without a login) and a
> GPU PC with enough free disk. Expect to fix small things the first time you run it. Your GPU (T1200 / Turing, compute 7.5) is supported
> by TensorRT 10 for FP32, FP16 and INT8; FP8 is not available on that GPU.

## What you must download (about 4-5 GB, one time)

| What | Where | Notes |
|---|---|---|
| **NVIDIA GPU driver** | already installed (driver 573 = CUDA 12.8) | check with `nvidia-smi` |
| **CUDA Toolkit 12.x** (12.8 matches your driver) | https://developer.nvidia.com/cuda-downloads (Windows, exe local) | choose *Custom* install and tick only *CUDA > Runtime* and *Development* (headers + libs). The installer sets `CUDA_PATH`. |
| **TensorRT 10.x GA for Windows (zip)** for CUDA 12.x | https://developer.nvidia.com/tensorrt (free NVIDIA login) | unzip anywhere, e.g. `C:\TensorRT-10.13.3.9` |
| Main project prerequisites | main README, Steps 0-2 | Visual Studio C++, CMake, Ninja, `setup_third_party.ps1` |

The TensorRT zip folder must contain `include\NvInfer.h`, `include\NvOnnxParser.h` and `lib\nvinfer_10.lib`, `lib\nvonnxparser_10.lib`.

## Build

```powershell
.\tensorrt\build_tensorrt.bat C:\TensorRT-10.13.3.9 "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
```
(The second argument can be left out if the `CUDA_PATH` environment variable is set.) Result: `build-tensorrt\bin\inference_cpp_02_tensorrt.exe`.

Want to only check that it compiles, without the libraries? `set CMAKE_EXTRA=-DTRT_COMPILE_ONLY=ON` before the command (the folders
still need the headers).

## Run

`run_tensorrt.bat` puts the TensorRT and CUDA DLLs on the PATH for the run:

```powershell
.\tensorrt\run_tensorrt.bat C:\TensorRT-10.13.3.9 --image input_images\image_1.jpg --precision fp16
```

The first run **builds the TensorRT engine** from `models\SmolVLM-256M-Instruct\onnx\vision_encoder.onnx` (takes a minute or two) and
stores it in `models\SmolVLM-256M-Instruct\trt\`. Later runs just load it.

| Option | Meaning | Default |
|---|---|---|
| `--precision fp32\|fp16\|int8` | engine precision | `fp16` |
| `--calib-dir <folder>` | pictures (jpg/png) for INT8 calibration; use ~50-100 *typical* pictures | built-in drawing (poor INT8 accuracy) |
| `--rebuild` | build the engine again | off |
| `--image`, `--prompt`, `--max-new`, `--variant`, `--model-dir` | same as the main program | see main README |

Expected printout: `vision encoder  ORT CPU: median ... ms   TensorRT fp16: median ... ms   speed-up ...x`, the cosine similarity
(`~0.9999` for fp16, `~0.99` for well-calibrated int8), then the usual timing table and `TEXT:`.

## What to look at when learning

* `build_engine()` - ONNX parser, optimization profile (fixed 512x512 shape), `kFP16`/`kINT8` flags, the INT8 `ImageCalibrator`.
* `TrtVisionEncoder::encode()` - TensorRT 10 API: `setInputShape`, `setTensorAddress`, `enqueueV3`, host/device copies on one CUDA stream.
* How it plugs in: it implements the same `IVisionEncoder` interface as the ONNX Runtime encoder (`src/engine/vision_encoder.hpp`).

## Troubleshooting

| Problem | Fix |
|---|---|
| `TENSORRT_ROOT is not set or has no include/NvInfer.h` | pass the folder that contains `include\` and `lib\` |
| `CUDA_ROOT ... cuda_runtime_api.h` | install the CUDA Toolkit *Development* component, or pass the CUDA folder as 2nd argument |
| `nvinfer_10.dll was not found` when running | run through `run_tensorrt.bat`, or add `TensorRT\lib` to `PATH` |
| `cannot deserialize engine` | the engine was built with another TensorRT/GPU; run once with `--rebuild` |
| TensorRT 11 instead of 10 | the code uses the TensorRT 10 API (INT8 entropy calibrator, `createNetworkV2(0)`); use TensorRT 10.x |
