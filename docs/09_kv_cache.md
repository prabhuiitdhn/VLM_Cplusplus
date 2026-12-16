# 09 - KV-cache: size, GQA, paging, prefix sharing and quantization

**30-second answer:** *The KV-cache stores every past token's keys and values so decode does not recompute the prompt. Its size is 2 x layers x KV-heads x head-dim x tokens x bytes;
GQA cuts it by sharing KV heads (3x for SmolVLM), paging removes allocation waste (42 % -> 0.6 % in my simulation), prefix sharing reuses common prompts, and quantizing the cache to 4-8 bits
shrinks it further. On the real model an 8-bit and a 4-bit cache gave the identical answer; 3 bits changed it.*

## 1. Concept

* **Size formula:** `bytes = 2 (K and V) x layers x kv_heads x head_dim x tokens x bytes_per_element`. SmolVLM-256M: 30 layers, **3** KV heads (9 query heads), head dim 64.
* **Why it matters:** decode reads the whole cache at every step, so cache bytes limit both memory (batch/context) and speed (bandwidth).
* **Attention variants:** MHA (one KV head per query head) -> GQA (groups share KV heads, 3x smaller here) -> MQA (a single KV head). MLA (DeepSeek) compresses KV into a latent vector.
* **Paged cache (PagedAttention):** fixed-size blocks + block tables instead of one big contiguous buffer per request.
* **Prefix sharing:** blocks with identical content (system prompt, same image) are shared with reference counts; copy-on-write when a sequence diverges.
* **Quantized cache:** KIVI-style recipe - **keys per-channel** (a few channels have large magnitude, so scale along the token axis), **values per-token**; 8-bit is nearly free, 4-bit
  usually fine, 2-3 bit needs care.
* **Other tricks:** sliding-window / attention-sink eviction (keep the first and last tokens), heavy-hitter eviction (H2O), offloading to CPU, fewer image tokens (crop/smaller tile).

## 2. How it works here

| What | Where |
|---|---|
| Size maths (`kv_bytes_per_token`), tables for lengths/batch/format | [`src/quant/kvcache.hpp`](../src/quant/kvcache.hpp), part A of [`inference_c++_09_kv_cache.cpp`](../src/apps/inference_c++_09_kv_cache.cpp) |
| Paged allocator with reference counts, waste simulation | `BlockAllocator`, `simulate_paging` (part B) |
| Cache fake-quantization (K per-channel, V per-token, 3-8 bits) | `fake_quant_kv` |
| Real model: quantize the cache right after prefill, then continue decoding | part C: `GenerateOptions::after_prefill` hook in [`vlm_pipeline.cpp`](../src/engine/vlm_pipeline.cpp), `OrtDecoder::kv_views()` in [`ort_decoder.cpp`](../src/engine/ort_decoder.cpp) |
| Real cache in the ORT loop | `present.* -> past_key_values.*` ([01](01_onnxruntime.md)) |
| Cache type flags in llama.cpp | `--kv-k/--kv-v` ([03](03_llamacpp.md)) |

## 3. Run

```powershell
.\build\bin\inference_cpp_09_kv_cache.exe --image input_images\image_2.jpg       # --no-model skips the real-model part
```

## 4. Measured

**Size (per token, 30 layers x 3 KV heads x 64):** fp32 46 080 B, fp16 23 040 B, 8-bit 11 520 B, 4-bit 5 760 B. At 4096 tokens, batch 1: fp16 90 MB, 4-bit 22.5 MB; at batch 8: 720 MB vs 180 MB.
Without GQA (9 heads) these would be 3x larger.

**Paging (64 requests, max 2048 tokens, block 16, fp16):** reserving the maximum wastes 42 % of 2880 MB; blocks waste 0.6 % (1688 MB used); sharing a 320-token prefix uses 26 % fewer blocks.

**Quantized cache on the real model (82-token prompt, 40 new tokens):**

| Cache bits | Cache size (82 tokens) | Output |
|---|---|---|
| fp32 (baseline) | 3.6 MB | "In this image we can see a woman walking on the road. In the background there are cars and a fence." |
| 8 | 0.90 MB | identical |
| 6 | 0.68 MB | identical |
| 4 | 0.45 MB | identical |
| 3 | 0.34 MB | diverges at token 3 ("... I can see a woman walking and I can see few cars ...") |

llama.cpp with a q8_0 cache saved about 40 MB RAM on 877 tokens but did not change speed on this small model ([03](03_llamacpp.md)).

## 5. Trade-offs

* **Quantization:** big memory win, small accuracy risk; most valuable for long context and large batches.
* **Paging:** needs a block-aware attention kernel (gather through block tables) and a scheduler; essential for serving, unnecessary for a single short request.
* **GQA:** decided at training time, free at inference.
* **Eviction:** saves memory but can lose information needed later.

## 6. Interview questions

**Derive the KV-cache size for a model.** `2 x layers x kv_heads x head_dim x seq x batch x bytes`; e.g. SmolVLM-256M fp16: 23 040 B per token, so 90 MB at 4096 tokens.

**Why is decode memory-bound and how does the cache come into it?** One token's math is tiny, but it must read all weights and the whole cache; bytes read per second (bandwidth) limits tokens/s.
Longer context makes the cache the dominant traffic.

**What do GQA and MQA change?** Fewer KV heads -> proportionally smaller cache and less bandwidth, with a small quality cost that training compensates.

**How does PagedAttention work?** The cache is split into blocks; each sequence has a block table; attention kernels gather blocks by table. Internal fragmentation is limited to the last block,
and blocks can be shared or freed independently.

**Why quantize keys per-channel and values per-token?** Key activations have a few outlier channels (consistent across tokens), so channel-wise scales capture them; values have no such structure, and per-token scales
are easy to compute as tokens arrive.

**What happens to prefill/TTFT when the cache is quantized?** Not much; the benefit appears in decode bandwidth and in how many requests/tokens fit in memory. Image tokens dominate prefill for VLMs (82 vs 877 tokens here).

**What is prefix caching worth for a VLM?** If many requests share the same image or system prompt, the whole image prefill (the expensive part) can be skipped.

**Where in the ORT loop is the cache and what is inefficient?** The `present.*` outputs become the next `past_key_values.*`; ORT allocates and concatenates every step. Pre-allocated buffers with IO binding avoid that.

## 7. Notes from building it

* Layout in the ORT graph is `[batch, kv_heads, seq, head_dim]`, so "per-channel for K" means reducing over the `seq` axis for each of the 64 channels.
* The experiment quantizes the cache **after prefill** (the 82 prompt tokens) and leaves newly decoded tokens in fp32 - a production system quantizes each token as it is written.
* `fake_quant_kv` quantizes then dequantizes in place, so accuracy effects are real but no memory is actually saved in the experiment (the table reports the size the cache *would* have).

## 8. Say it in 30 seconds

"KV bytes = 2 x layers x kv-heads x head-dim x tokens x bytes. GQA gives 3x for this model; paging cut simulated waste from 42 % to 0.6 %; and quantizing the cache to 4 bits - keys per channel, values per token - kept the
real model's answer identical while using a quarter of the memory. Three bits finally changed the text."
