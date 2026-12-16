# 07 - FP8: E4M3 and E5M2 (simulated in C++)

**30-second answer:** *FP8 keeps one byte per value like INT8 but uses a sign, exponent and mantissa, so the spacing between values grows with magnitude. E4M3 (more precision) is
used for weights and activations, E5M2 (more range) for gradients. With a per-tensor scale it handles outliers that break per-tensor INT8. Real hardware support starts at Ada/Hopper;
my T1200 (Turing) has none, so I implemented the formats in software to study accuracy.*

## 1. Concept

| Format | Bits (sign/exp/man) | Bias | Max finite | Specials |
|---|---|---|---|---|
| **E4M3** (the "fn" variant) | 1/4/3 | 7 | 448 | no infinity; one NaN pattern (S.1111.111) |
| **E5M2** | 1/5/2 | 15 | 57 344 | IEEE-like: infinities and NaNs |

* Value of a normal number: `(1 + m/2^M) x 2^(e - bias)`; subnormals when `e = 0`: `m/2^M x 2^(1-bias)`.
* **Per-tensor scaling:** divide the tensor by `amax / max_finite` before casting, multiply back after. Without scaling, small values underflow and large ones saturate.
* **Saturating cast:** values beyond the maximum clamp to it (hardware casts do this) instead of becoming inf/NaN.
* **Why E4M3 for forward, E5M2 for backward:** forward tensors need precision; gradients need dynamic range.
* **Hardware:** FP8 tensor cores on Ada (sm_89), Hopper (sm_90) and Blackwell; none on Turing/Ampere.
* **Scaling strategies in real systems:** *delayed* scaling (use amax history from earlier steps) or *dynamic* (compute now); per-tensor or finer (per-channel / block-scaled formats such as MXFP8).

## 2. How it works here

| What | Where |
|---|---|
| `fp8_decode` (bit pattern -> float), `fp8_encode` (round to nearest even, saturating) | [`src/quant/fp8.hpp`](../src/quant/fp8.hpp) |
| `fp8_quantize` / `fp8_dequantize` with a per-tensor scale | same file |
| Comparison with INT8 on a real weight (`layers.0.mlp.down_proj`, 576x1536) | [`inference_c++_07_quant_fp8.cpp`](../src/apps/inference_c++_07_quant_fp8.cpp) |

Encoding is done by comparing against all 128 non-negative codes (simple and obviously correct; hardware does it with bit tricks).

## 3. Run

```powershell
.\build\bin\inference_cpp_07_quant_fp8.exe
```

## 4. Measured (real SmolVLM weights)

| Format (1 byte/value) | Relative error |
|---|---|
| FP8 E4M3, per-tensor scale | 2.64 % |
| FP8 E5M2, per-tensor scale | 5.27 % |
| INT8 per-tensor | 3.37 % |
| INT8 per-channel | **0.92 %** |
| *Heavy-tailed copy (rare 40x outliers):* FP8 E4M3 / INT8 per-tensor | **2.67 %** / 34.05 % |

E4M3 values just above 1.0 are 1, 1.125, 1.25, ... (3 mantissa bits = 8 steps per octave).

## 5. Trade-offs

* **Pros:** no integer calibration headaches, robust to outliers, hardware-accelerated on new GPUs, usable for weights, activations *and* KV-cache; halves memory vs FP16.
* **Cons:** needs Ada/Hopper+; fewer mantissa bits than INT8 for well-behaved data (see per-channel INT8 winning above); scaling must be managed; ecosystem still younger than INT8.
* **Choose it when:** the GPU supports it and activations have outliers (LLM inference and training on Hopper/Ada/Blackwell).

## 6. Interview questions

**INT8 vs FP8?** INT8: 256 evenly spaced levels, great for tame distributions, needs good scales. FP8: ~log-spaced levels, handles wide ranges and outliers at coarser relative precision.

**Why two FP8 formats?** Trade exponent bits (range) against mantissa bits (precision): E4M3 for weights/activations, E5M2 for gradients.

**Why does E4M3 have max 448?** With 4 exponent bits (bias 7) and no infinities, the top exponent still holds finite numbers: 1.110 x 2^8 = 448 (the 1.111 pattern is NaN).

**What does per-tensor scaling do?** Maps the tensor's absolute maximum to the format's maximum so the whole dynamic range is used; the scale is stored in higher precision.

**Does FP8 help on a Turing GPU?** No hardware path; frameworks would emulate it slowly. Use INT8/FP16 there. This lab exists to study the numerics anyway.

**FP8 for the KV-cache?** Halves cache memory versus FP16 (doubling the batch or context that fits) with usually small accuracy impact; vLLM/TensorRT-LLM expose it as an option.

**What is the effect of rounding mode and saturation?** Round-to-nearest-even avoids bias; saturation avoids inf/NaN poisoning a whole tensor.

## 7. Notes from building it

* The NaN pattern differs per format (E4M3fn has no inf; E5M2 does) - the decoder needs a flag.
* On a normal-distributed weight matrix per-channel INT8 beats FP8; FP8's advantage shows up only with heavy tails - a good "it depends" answer in an interview.

## 8. Say it in 30 seconds

"I implemented E4M3 and E5M2 in C++ with round-to-nearest-even and saturation, and compared them to INT8 on real weights: on normal data per-channel INT8 is better (0.9 % vs 2.6 %), but
with rare 40x outliers FP8 stays at 2.7 % while per-tensor INT8 collapses to 34 %. That is why FP8 is the default on Hopper-class GPUs."
