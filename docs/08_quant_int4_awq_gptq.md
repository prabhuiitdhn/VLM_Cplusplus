# 08 - 4-bit weight-only quantization: RTN, AWQ and GPTQ

**30-second answer:** *4-bit weights make a 256M-parameter decoder about 4x smaller than fp16 and, because decoding is memory-bound, much faster per token. Plain rounding (RTN) loses
accuracy; AWQ protects the weight columns that see large activations by scaling them up before rounding; GPTQ rounds one column at a time and pushes each rounding error onto the
remaining columns using the inverse Hessian of the layer's inputs. I implemented all three, the packed GPTQ/AWQ checkpoint layouts, and the W4A16 kernel contract in C++.*

## 1. Concept

* **Group-wise quantization:** every group of 64 (or 128) input weights shares one fp16 scale and one 4-bit zero-point: `w ~ (q - z) x s`, `q` in 0..15. Overhead is about
  (16 + 4)/64 = 0.31 bits per weight at group 64.
* **W4A16:** weights 4-bit, activations stay fp16; the kernel dequantizes on the fly inside the matrix-vector product. Decode reads 4x fewer weight bytes -> faster (memory-bound).
  Prefill is compute-bound, so weight-only 4-bit does *not* speed it up much.
* **RTN:** round every weight independently - the baseline.
* **AWQ (Activation-aware Weight Quantization):** weights multiplied by large activations matter more. Scale columns by `s_c = mean|x_c|^alpha` (normalised) *before* rounding and divide
  by `s_c` at run time; `alpha` is chosen by grid search on calibration data (found 0.25 here).
* **GPTQ:** with `H = 2/n X^T X` (+ damping), quantize column `i`, compute the rounding error, and update the not-yet-quantized columns `j > i` by `err x Hinv[i, j]` (using the Cholesky
  factor of `H^-1`). Group scales are taken from the already-updated weights.
* **Packed formats:** GPTQ (AutoGPTQ) stores 8 consecutive **input** channels per int32 (`qweight [cols/8, rows]`). AWQ stores 8 **output** channels per int32 in the order
  `0,2,4,6,1,3,5,7` (`qweight [cols, rows/8]`) so its GPU dequantizer can unpack with few instructions.

## 2. How it works here

| What | Where ([`src/quant/int4.hpp`](../src/quant/int4.hpp)) |
|---|---|
| RTN, group params (asymmetric, zero stays representable) | `quantize_rtn`, `detail::group_params` |
| AWQ search | `quantize_awq` (grid of 21 alphas, evaluated on up to 64 samples) |
| GPTQ (Hessian, damping, Cholesky, column loop) | `quantize_gptq`, `detail::cholesky_lower`, `detail::invert_lower` |
| Output-error metric `mean ||(W - W_hat) x||^2` | `output_error` |
| Packed layouts and round-trip | `pack_gptq/unpack_gptq`, `pack_awq/unpack_awq` |
| W4A16 GEMV (dequantize inside the dot product) | `gemv_w4a16` |
| Experiment | [`inference_c++_08_quant_int4_awq_gptq.cpp`](../src/apps/inference_c++_08_quant_int4_awq_gptq.cpp) |

## 3. Run

```powershell
.\build\bin\inference_cpp_08_quant_int4_awq_gptq.exe                  # --group 64 --calib 2048 --tensor <name part>
.\build\bin\inference_cpp_08_quant_int4_awq_gptq.exe --calib 128      # see GPTQ overfit warning
```

## 4. Measured (real q_proj weight, 2048 calibration vectors, 128 held-out)

| Method | Output MSE | vs RTN | Quantization time |
|---|---|---|---|
| RTN | 179.2 | 100 % | 2 ms |
| AWQ (alpha 0.25) | 169.3 | 94.5 % | 461 ms |
| GPTQ | 98.9 | **55.2 %** | 276 ms |

* Size: fp16 0.633 MB -> int4 0.171 MB (3.7x) including scales and zeros.
* Pack/unpack round trips pass for both layouts; the W4A16 GEMV matches "dequantize then matmul" to 1.6e-6.
* With only 128 calibration vectors (fewer than the 576 columns) GPTQ overfits and does **worse** than RTN (156 % in the synthetic test) - the program prints a warning.
* Whole model: ORT `_q4` graphs ran at ~145 tok/s vs 34 tok/s fp32; llama.cpp `Q4_K_M` is 119 MB vs 313 MB f16 ([01](01_onnxruntime.md), [03](03_llamacpp.md)).

## 5. Trade-offs

* **Pros:** ~4x smaller, faster decode on memory-bound hardware, fits small devices, no activation quantization problems.
* **Cons:** calibration and quantization time (GPTQ: Hessian per layer), accuracy risk at 3-4 bits especially on small models, little prefill speed-up, kernel/format fragmentation
  (GPTQ vs AWQ vs GGUF vs bitsandbytes).
* **Choose it when:** deploying LLM decoders on edge or single-GPU boxes where memory and decode speed matter.

## 6. Interview questions

**Why does 4-bit speed up decode but not prefill?** Decode is bandwidth-bound: each token streams all weights, so 4x fewer bytes means up to ~4x faster. Prefill reuses each weight across many tokens
and is compute-bound, so smaller weights barely help (and dequantization adds work).

**AWQ vs GPTQ - how do they differ?** AWQ is a scaling method: protects salient channels, no weight updates, fast, robust with little data. GPTQ is an error-compensation method: second-order, slower,
usually the lowest error at 3-4 bits. Both end up as the same W4A16 inference kernel.

**Why does GPTQ need calibration data much larger than the layer width?** `H = X^T X` must be well conditioned; with fewer samples than columns it is rank-deficient and the method fits the calibration
samples instead of the layer (we saw it lose to RTN).

**What is the damping term?** A small value (1 % of the mean diagonal) added to `H` so its Cholesky factorization is stable.

**What does group size trade off?** Smaller groups -> better accuracy (finer scales) but more scale/zero overhead and slower kernels; 128 is common, 64 for small models.

**Why asymmetric zero-points at 4 bits?** Only 16 levels exist; a zero-point uses them all when a group's range is not centred.

**How is 4-bit packed and why the weird AWQ order?** Eight 4-bit values per int32; AWQ's `0,2,4,6,1,3,5,7` order matches the bit tricks of its GPU dequant kernel.

**Which layers do you keep in higher precision?** Embeddings/lm_head, norms, and often the first/last layers or the vision tower. In `Q4_K_M` llama.cpp also keeps sensitive tensors at 6 bits; the 576-wide
embedding even fell back to `Q5_0` because k-quants need row sizes divisible by 256 ([03](03_llamacpp.md)).

## 7. Notes from building it

* GPTQ's inverse Hessian: `H = L L^T`, `H^-1 = L^-T L^-1`, then the *upper* Cholesky factor of `H^-1` drives the column updates.
* Dead input columns (zero Hessian diagonal) must be zeroed and set to 1 on the diagonal.
* 576 is divisible by 64 but not 128, so group 64 is the default for this model.

## 8. Say it in 30 seconds

"I implemented RTN, AWQ and GPTQ from scratch in C++ and measured output error on a real layer: AWQ cut it by 5 %, GPTQ by 45 %, and GPTQ only works with calibration data much larger than the layer width.
I also implemented both packed checkpoint layouts and the W4A16 GEMV, which is what vLLM, TensorRT-LLM and llama.cpp run at inference time."
