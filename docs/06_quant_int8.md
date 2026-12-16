# 06 - INT8 quantization: scales, per-channel, W8A8 and SmoothQuant

**30-second answer:** *INT8 stores each weight in one byte plus a scale (value = int8 x scale). One scale per output channel keeps the error about 4x lower than one
scale for the whole matrix. W8A8 quantizes the activations too so the matrix multiply runs in integers; a few huge activation channels break that, and SmoothQuant fixes it
by moving the outliers into the weights.*

## 1. Concept

* **Symmetric quantization:** `scale = max|w| / 127`, `q = round(w / scale)` clamped to [-127, 127]; dequantize with `w' = q x scale`. No zero-point needed when data is centred.
* **Granularity:** per-tensor (one scale), per-channel (one scale per output row, standard for weights), per-group (a scale per N values - used by 4-bit, see [08](08_quant_int4_awq_gptq.md)).
* **Weight-only vs W8A8:** weight-only saves memory/bandwidth. W8A8 also quantizes activations (usually *dynamic*: scale from the current vector) so the product runs as
  `int8 x int8 -> int32` on INT8 tensor cores / VNNI, then `y = acc x scale_w x scale_x`.
* **Why outliers hurt:** one activation channel 60x larger than the rest sets the per-tensor activation scale, so the other channels use only a few of the 255 levels.
* **SmoothQuant:** `s_c = max|x_c|^a / max|w_c|^(1-a)`; divide activations by `s`, multiply the weight columns by `s`. The layer output is mathematically unchanged, but the
  activation range is flattened. `a = 0.5` is the usual start.
* **PTQ vs QAT:** post-training quantization calibrates a trained model; quantization-aware training simulates rounding during training for better low-bit accuracy.

## 2. How it works here

| What | Where |
|---|---|
| `quantize_int8` (per-tensor / per-channel), `dequantize` | [`src/quant/int8.hpp`](../src/quant/int8.hpp) |
| Dynamic activation quantization `quantize_acts` and integer GEMV `gemv_w8a8` (int32 accumulator) | same file |
| `smooth_scales` (SmoothQuant) | same file |
| The experiment on a real weight (`layers.0.self_attn.q_proj`, 576x576) | [`inference_c++_06_quant_int8.cpp`](../src/apps/inference_c++_06_quant_int8.cpp) |
| Real weights from `model.safetensors` | [`src/quant/safetensors.cpp`](../src/quant/safetensors.cpp), [`weights.hpp`](../src/quant/weights.hpp) |
| Ready-made INT8 graphs in the repo | `models/.../onnx/*_uint8.onnx` run with `--variant _uint8` ([01](01_onnxruntime.md)) |

## 3. Run

```powershell
.\build\bin\inference_cpp_06_quant_int8.exe                    # --tensor layers.3.mlp.down_proj.weight to pick another matrix
```

## 4. Measured (real SmolVLM weights)

| Experiment | Result |
|---|---|
| Weight error, per-tensor vs per-channel | 4.17 % vs **1.00 %** |
| W8A8 output error (per-channel weights, dynamic activations) | 1.34 % |
| With one activation channel x60: plain W8A8 vs SmoothQuant (a=0.5) | 4.06 % vs **1.10 %** |
| Size of the matrix | 1.27 MB (fp32) -> 0.32 MB (int8) + 576 scales |
| Whole model on CPU (ORT `_uint8` graphs) | TTFT 0.5 s vs 0.8 s, ~100 vs 34 tok/s ([01](01_onnxruntime.md)) |

## 5. Trade-offs

* **Pros:** 4x smaller than fp32 (2x vs fp16), integer tensor cores are fast, mature tooling everywhere (ORT, TensorRT, OpenVINO, TFLite).
* **Cons:** needs calibration data for static activation scales; transformers have activation outliers; some operators stay in higher precision; speed-up depends on hardware support.
* **Choose it when:** the hardware has INT8 units (Turing+ GPUs, VNNI CPUs, NPUs) and you are compute-bound; for decode on memory-bound devices, 4-bit weight-only often wins.

## 6. Interview questions

**Symmetric vs asymmetric quantization?** Symmetric uses only a scale (zero maps to zero), cheaper kernels. Asymmetric adds a zero-point to use the full range of skewed data (activations after ReLU/GELU).

**Why per-channel for weights?** Rows have very different ranges; one scale lets the largest row waste levels for all others (4.17 % vs 1.00 % here). Per-channel scales cost one extra multiply per output channel.

**Static vs dynamic activation quantization?** Static: scales fixed from calibration data (fastest, needs good calibration). Dynamic: computed per input at run time (no calibration, a little overhead).

**What is the int32 accumulator for?** Products of two int8 values need 16 bits and sums of many products overflow int8/int16; accumulate in int32 and rescale once at the end.

**Why do LLM activations have outliers and what do you do?** A few channels carry very large magnitudes. Use SmoothQuant, per-token/per-group activation scales, keep sensitive layers (first/last, norms, lm_head) in higher precision, or use weight-only quantization.

**When is INT8 *not* faster?** When memory-bound with tiny batches (dequantization overhead, kernels not optimised), when the hardware lacks INT8 units, or when many layers fall back to fp32.

**How do you debug an accuracy drop?** Quantize layer by layer to find the sensitive ones, compare per-layer output error (like this lab), try per-channel/per-group scales, better calibration data, SmoothQuant, or QAT.

**Why did `--variant _int8` fail on CPU?** The graph uses `ConvInteger` with int8 weights, which ORT's CPU provider does not implement; `_uint8` uses a supported combination ([01](01_onnxruntime.md)).

## 7. Notes from building it

* Clamp to [-127, 127] (not -128) keeps the range symmetric.
* `std::nearbyint` rounds to even, like most hardware converters.
* All activations in this lab are real RMS-normalised token embeddings (layer-0 inputs), with a deliberate x60 outlier injected for the SmoothQuant test.

## 8. Say it in 30 seconds

"Per-channel INT8 cut one matrix's error from 4.2 % to 1.0 %. For W8A8 I used dynamic activation scales and an int32 accumulator, and when I injected an outlier channel the error
went to 4 %; SmoothQuant's scale migration brought it back to 1.1 %."
