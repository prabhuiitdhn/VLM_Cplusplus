# SmolVLM on Ambarella CV3-AD685 — ONNX → FlexiBin: Notes & Interview Prep

Model family: **SmolVLM-256M** (SigLIP vision encoder + pixel-shuffle connector, SmolLM2-135M decoder).
Toolchain: Ambarella ADK (`/opt/cvtools/adk`), CVflow backend 3.9.0.0.2218, target `cv3-ad685`.

```
 image tile 512x512 ──► [vision_encoder] ──► image_features [1,64,576] ─┐
 prompt token ids  ──► [embed_tokens]   ──► inputs_embeds  [1,1,82,576] ├─► merge (ARM) ─► [decoder] ─► logits + KV cache
                                                                        ┘                     ▲   │
                                                                               past_keys/values └───┘ (ARM loop)
```

---

## 1. Step-by-step: ONNX → FlexiBin (with the challenges hit)

| # | Step | Command / artefact | Challenge hit → fix |
|---|------|--------------------|---------------------|
| 1 | Inspect ONNX I/O, opset, op list | `onnx.load(..., load_external_data=False)` | Dynamic dims (`batch_size`, `num_images`, `sequence_length`, …), 5D input, ORT-only ops |
| 2 | Make I/O **static & 4D** | `fix_onnx_io_shapes.py`, `fix_embed_tokens_shapes.py`, `fix_io_static_4d.py` | CVflow wants static **P,D,H,W** (≤4D). Insert `Reshape` so the inner graph still sees the original rank |
| 3 | Remove **unsupported ops** | `remove_nonzero.py`, `decompose_ort_contrib_ops.py` | `NonZero` (data-dependent shape), `GroupQueryAttention`, `RotaryEmbedding`, `(Skip)SimplifiedLayerNormalization` (com.microsoft) |
| 4 | Respect **I/O count limit** | `pack_kv_cache.py` | Decoder had 63 inputs / 61 outputs; flexidag cvtask has 16 input slots (`input[0..15]` in `*_flexidag.csv`) |
| 5 | **Verify numerically** after every surgery | `--verify` (onnxruntime, original vs modified) | All passed: max\|diff\| = 0 (encoder, embed, KV packing); decoder decomposition 8.4e-4 on logits, 100 % argmax match |
| 6 | Prepare **DRA / test inputs** | `inputs/<layer>/*.bin`, raw, size = ∏dims × bytes(DF) | `attention_mask` 83 B / `position_ids` 1 B → `cannot reshape array of size 83 into (1,1,1,164)` → regenerate 164 B / 82 B |
| 7 | Fill **Makefile.in** | `USR_ONNX_FILE`, `USR_TEST_INPUT_*`, `USR_TEST_OUT_LAYER`, DF/DIM, DRA opts | One block per input **in ONNX input order**; first `=`, rest `+=`; DF must match the `.bin` dtype |
| 8 | Configure build dir | `mkdir cvb && cd cvb && remoteconfig "$(realpath ..)"` | `Failed to generate configure in ../!` → **use an absolute path** (remoteconfig re-checks a relative path after `chdir`) |
| 9 | | | `cannot find input file cvb/.../cvlib_listc.in` → `configure.ac` used recursive `find … *.in` + `sed s/\.in//g`; fixed with `-maxdepth 1` and `s/\.in$//` |
| 10 | Build (prepare → cnngen/DRA → split → cvtask compose → flexibin) | `make` (env: `source /opt/cvtools/env/env_set.sh cv3-ad685`) | Log `cvb/out/log/cvflowbackend.prepare_stage.INFO`; check `parser_summary.json` → `STATUS: SUCCESS` |
| 11 | Run on board (BUB / AVF daemon) | `cvb/out/<net>_bub_run_dir/run.sh` | Decoder: `## Check FLEXI CREATE function on Slot-0!` (see §3) |
| 12 | Profile | `bub_out/.../cvtask.log` `start-cycle` / `end-cycle` | Cycles are on the 12.288 MHz audio clock → `ms = cycles / 12 288` |

**Output artefact:** `cvb/out/deploy/build_output/flexibin/flexibin0.bin` (+ `*_flexidag.csv`, `*.mnft`).

---

## 2. Things to be aware of

- **Toolchain/env:** always `source /opt/cvtools/env/env_set.sh cv3-ad685`. One decoder log ran from `/opt/cvtools/cv6/...` (wrong chip env = wrong binary).
- **remoteconfig:** absolute source path only; build dirs inside the source dir need the `configure.ac` `-maxdepth 1` fix.
- **Static everything:** batch, sequence, past length are compiled in. A new sequence length means a new flexibin.
- **≤4D tensors, ≤16 inputs per cvtask.** Pack/reshape on the host side.
- **No data-dependent shapes:** `NonZero`, boolean indexing, `If`/`Loop` must be removed or constant-folded.
- **ORT-optimized exports are not portable:** onnxruntime-genai / ORT optimizer emit `com.microsoft` ops. Prefer a plain export, or decompose.
- **DF must match the bin file:** DF = `sign,size,expoffset,expbits`; `1,2,0,7` = fp32, `1,1,0,4` = fp16, `0,0,0,0` = u8, `0,1,0,0` = u16.
  -  The encoder uses `USR_TEST_INPUT_DF = 1,2,0,4` but `pixel_values/*.bin` is fp32 (3 145 728 B) → should be `1,2,0,7`. **Verify.**
- **int64 does not exist in DF:** token ids / positions go in as u8/u16/i32 (`input_ids` u16 works since vocab 49 280 < 65 536; `position_ids` u8 only works while positions < 256).
- **Quantization:** `USR_DRA_OPT = act-force-fx8,coeff-force-fx8` everywhere. Fine for CNN-like encoders; **risky for the LLM** (logits, attention, RMSNorm). Evaluate fx16 for the decoder.
- **Additive attention mask −10000** inflates the activation range before `Softmax` → bad for fx8. Keep that path ≥fx16 or use a smaller mask value.
- **Freezing assumptions (encoder):** 1 real image per call, full 512×512 tile (mask all ones). Padded/partial tiles silently give wrong features.
- **Prompt length is fixed (82).** Pad and mask on the ARM side.
- **Memory:** three flexibins ≈ 350 MB. They must fit the CV memory pool together, plus I/O and KV buffers.

---

## 3. Deployment of the three models

### Runtime flow (ARM app + 3 FlexiDAGs)
1. **Pre-process (ARM):** resize/split image into 512×512 tiles, normalize → `pixel_values` fp32 `[1,3,512,512]`; tokenize prompt → `input_ids` u16 `[1,1,1,82]`.
2. **vision_encoder** (per tile) → `image_features [1,64,576]`.
3. **embed_tokens** → `inputs_embeds [1,1,82,576]`.
4. **Merge (ARM):** replace `<image>` token rows with the 64 image-feature rows per tile.
5. **decoder** → `logits`, `present_keys/values`. ARM does argmax/sampling and keeps the KV cache (layer *i* = channels `3i..3i+2`). Repeat until EOS.
6. **Detokenize (ARM).**

### Deployment checklist
- Copy `flexibin0.bin` per model; open each via the CV flexidag API (create → set I/O buffers → run). The BUB `run.sh` / AVF daemon is the reference.
- Allocate CV-shared, cache-coherent buffers for I/O. Respect DRAM pitch alignment (`DPA`, 128 B default on CV3).
- Load all three once at start-up; reuse the buffers each token.

### Challenges to expect
| Challenge | Why | Mitigation |
|-----------|-----|-----------|
| **FlexiDAG create fails (decoder)** — `## Check FLEXI CREATE function on Slot-0!` | Largest flexibin (139.6 MB) + ~132 MB NVP code/weights; likely exceeds the CV memory pool (not yet confirmed from the dump) | Enlarge the CV memory region (DTS/bootloader), split the decoder into 2–3 flexidags (layers 0-14 / 15-29), drop full `logits` |
| Autoregressive loop | Static shapes: `present` (164) ≠ next `past` (82) | Separate **prefill** (S = 82, no past) and **decode** (S = 1, fixed max-cache + mask) models |
| Logits size | `[1,1,82,49280]` fp32 = 16 MB written per run | Output only the last token (`[1,1,1,49280]`) |
| embed_tokens cost | Table stored fp32 (113.5 MB) and Gather takes 20 ms on GVP | Do the lookup on ARM (82 row memcpy) or quantize the table |
| Accuracy after fx8 | LLM sensitive to activation quantization | fx16 / mixed precision for the decoder; compare logits vs ONNX on device |
| ARM↔CV sync / cache coherency | Shared buffers | Cache clean/invalidate around runs; use the SDK's CV memory allocators |
| Throughput | 3 models + ARM glue per token | Pipeline encoder/embedding with the decoder; encoder runs once per image, not per token |

---

## 4. Graph surgery done for CVflow compatibility

### vision_encoder (`vision_encoder.onnx` → `_static4d_nononzero.onnx`)
| Problem | Surgery | Result |
|---------|---------|--------|
| `pixel_values [B,N,3,512,512]` 5D, dynamic dims | Static 1s; expose 4D `[1,3,512,512]`, `Reshape` → 5D internally (later folded away) | Static 4D I/O |
| `NonZero` ×2 (unsupported) | (a) "real image" filter → constant `arange(1)` (all images real); (b) patch-position ids from `pixel_attention_mask` → mask frozen to all-ones, positions constant-folded | `NonZero`, `GatherND`, `ScatterND`, `Where`, `Expand` gone |
| Leftover mask/shape logic | Constant folding (onnxruntime), `Shape` → const, `GatherND` identity → `Identity`, `Reshape` chain collapse, dead-node prune | Only Conv/MatMul/Add/Mul/Sub/Div/Pow/Sqrt/ReduceMean/Softmax/Tanh/Reshape/Transpose |
| `pixel_attention_mask` input | Removed (no attention masking in this export anyway) | 1 input |
| Verified | ORT original vs new | max\|diff\| = 0 |

### embed_tokens (`embed_tokens.onnx` → `_static.onnx`)
| Problem | Surgery | Result |
|---------|---------|--------|
| `input_ids [B,S]` int64 dynamic; `Gather` would yield 5D for 4D ids | Input `[1,1,1,82]` + `Reshape` → `[1,1,82]` before `Gather` | Output `[1,1,82,576]`, max\|diff\| = 0 |

### decoder (`decoder_model_merged.onnx` → `_static4d_std_packedkv.onnx`)
| Problem | Surgery | Result |
|---------|---------|--------|
| Dynamic `batch/sequence/past/total` | batch = 1, S = 82, past = 82, total = 164; pad <4D to 4D + internal `Reshape` | Static 4D |
| `SimplifiedLayerNormalization` (1) | RMSNorm: `x / sqrt(mean(x²)+1e-5) * w` | std ops |
| `SkipSimplifiedLayerNormalization` (60) | `Add` (residual) + RMSNorm; residual output via `Identity` | std ops |
| `RotaryEmbedding` (60) | shared `Gather(cos/sin_cache, position_ids)`; `x1·cos − x2·sin`, `x2·cos + x1·sin`, `Concat` (non-interleaved, head 64) | std ops |
| `GroupQueryAttention` (30), 9 Q heads / 3 KV heads | `present = Concat(past, new)`; KV repeat ×3 via `Split/Concat` (4D only); `QKᵀ·0.125 + mask → Softmax → ·V`; mask built once from `attention_mask` (causal, `j ≤ Σmask − S + i`) | logits max\|diff\| 8.4e-4, argmax 100 % |
| 63 inputs / 61 outputs > limit | Pack KV: `past_keys/values [1,90,82,64]` (30 layers × 3 heads) → 60 `Slice`; `present_keys/values [1,90,164,64]` ← 2 `Concat` | **5 inputs / 3 outputs**, max\|diff\| = 0 |

**Surgery techniques to name in an interview:** shape freezing, rank adaptation with Reshape, constant folding with assumptions, contrib-op decomposition, I/O packing, dead-code elimination, verification against an ORT reference.

---

## 5. Important parameters (Makefile.in)

| Parameter | Meaning | Used here |
|-----------|---------|-----------|
| `USR_ADK_PATH` | ADK install | `/opt/cvtools/adk` |
| `USR_NETWORK` | FlexiDAG name (≤22 chars, unique) | `vision_encoder`, `embed_tokens`, `vision_decoder` |
| `USR_PARSER_ENV` | Front-end parser | `onnx` |
| `USR_ONNX_FILE` | Model to compile | the surgery output |
| `USR_GRAPH_SURGERY_FLAG/OPT/*_LAYER/DIM` | ADK built-in surgery (`SetIOShapes,CutGraph`) | `0` (done offline in Python) |
| `USR_DRA_MODE` | Dynamic-range-analysis algorithm (v2/v3) | `2` |
| `USR_DRA_OPT` | Quantization forcing | `act-force-fx8,coeff-force-fx8` |
| `USR_TEST_INPUT_DRA_DIR` / `_DIR` | Calibration / test data per input | `../inputs/<layer>` |
| `USR_TEST_INPUT_LAYER` | Input names, **ONNX order**, `=` then `+=` | 1 / 1 / 5 inputs |
| `USR_TEST_INPUT_DF` | Input data format `sign,size,expoff,expbits` | fp32 `1,2,0,7`, u16 `0,1,0,0`, u8 `0,0,0,0` |
| `USR_TEST_INPUT_CF` | Color format (`2` = binary tensor) | `2` |
| `USR_TEST_INPUT_DIM` | P,D,H,W | per input |
| `USR_TEST_INPUT_MEAN/SCALE` | In-graph normalization (`(x−mean)/scale`) | empty (done on ARM) |
| `USR_TEST_INPUT_DRAM_FORMAT/DPA` | DRAM layout / pitch alignment | default (raster, 128 B) |
| `USR_TEST_OUT_LAYER` | Output names | `image_features` / `inputs_embeds` / `logits, present_keys, present_values` |
| `USR_TEST_FORCE_OUT_DF` | Output data format (must be set for all outputs if set) | fp32 |
| `USR_OUTPUT_FP32_FLAG` | Force fp32 outputs | empty |
| `USR_HEADER_FLAG` | Emit C header for I/O | decoder `1` |
| `USR_BATCH_SIZE` | Batch mode (N× DRAM) | empty (1) |
| `USR_SUPERDAG_TYPE` | SuperDAG packaging | `7` |
| `USR_BUB_FWK_DIR`, `USR_BUB_FWK_CVAPI_VER` | Board framework for on-chip run | ambacv pkg, `7` |

**DF cheat sheet:** `0,0,0,0` u8 · `1,0,0,0` s8 · `0,1,0,0` u16 · `1,2,0,0` s32 · `1,1,0,4` fp16 · `1,2,0,7` fp32 · `0,0,3,0` fx8 (5.3).

---

## 6. Metrics from the generated FlexiBins

Clocks on board (`cat /proc/ambarella/clock`): **NVP 1008 MHz**, **GVP 1008 MHz**, VDSP 912 MHz, Cortex 1608 MHz, DDR 2808 MHz, timer = audio clock **12.288 MHz**.
Latency = (end-cycle − start-cycle) / 12.288 MHz.

| Metric | vision_encoder | embed_tokens | decoder (packed KV) |
|--------|----------------|--------------|---------------------|
| Input(s) | `pixel_values` 1,3,512,512 (fp32) | `input_ids` 1,1,1,82 (u16) | 5 inputs (embeds, mask, pos, past K/V 1,90,82,64) |
| Output(s) | `image_features` 1,64,576 | `inputs_embeds` 1,1,82,576 | `logits` 1,1,82,49280 + present K/V 1,90,164,64 |
| Parser status | SUCCESS | SUCCESS | SUCCESS |
| Quantization | fx8 act / fx8 coeff, DRA v2 | same | same |
| **FlexiBin size** | **96.3 MB** (96 321 088 B) | **113.6 MB** (113 603 136 B) | **139.6 MB** (139 594 560 B) |
| CVTasks (engine) | task_0 GVP (input prep, 2 splits) → task_1 **NVP** (27 splits) | task_0 **GVP** (18 splits) | task_0 GVP (1) → task_1 **NVP** (27) → task_2 GVP (1, output write) |
| NVP code/weights DRAM | 91.8 MB | – | 132.8 MB |
| DRAM traffic / inference (R+W) | GVP 10.2 MB + NVP 426.2 MB | 1.8 MB | 5.0 + 15.2 + 29.7 MB |
| **Latency on board** | **34.7 ms** (426 306 cycles; task_0 0.85 ms, task_1 33.8 ms); earlier build 43.9 ms | **20.1 ms** (246 389 cycles) | **not run** — FLEXI CREATE fails |
| Throughput | ≈ 28.8 tiles/s | ≈ 50 prompts/s | – |
| Note | NVP-bound | Embedding table kept **fp32** (49 280×576×4 = 113.5 MB ≈ whole binary) → move to ARM | Fits I/O limit; next blocker is memory / prefill-vs-decode |

**Total on-board footprint:** ≈ 350 MB of flexibins + I/O + KV buffers.

### Readings to remember
- The encoder is the main compute cost per tile (~35 ms; 426 MB of DRAM traffic → partly bandwidth-bound).
- embed_tokens is wasteful on CVflow (20 ms and 113 MB for a table lookup). On ARM it is microseconds.
- The decoder binary compiles; on-board creation is the open issue (memory sizing).

---

## Quick interview Q&A

- **Why static 4D?** CVflow compiles a fixed DAG with fixed DRAM layouts (P,D,H,W); there is no runtime shape inference.
- **Why NonZero fails?** Its output shape depends on the data, so it can't be statically allocated. Fold it with known assumptions or move it to the host.
- **How did you prove surgery correctness?** ORT A/B on identical inputs: max\|diff\| and argmax agreement after every step.
- **What does DRA do?** It runs calibration data to find per-tensor ranges and picks fixed-point formats (fx8/fx16) per activation and weight.
- **How to cut decoder latency?** Prefill/decode split, last-token logits only, fx16 only where needed, KV cache kept in CV memory (no copy), fuse embedding on ARM.
- **How do you measure runtime?** From the cvtask.log cycle stamps on the 12.288 MHz audio-clock timer; check engine clocks via `/proc/ambarella/clock`.
