# 04 - vLLM: serving many users (and how a C++ client talks to it)

**30-second answer:** *vLLM is a Python/CUDA serving engine. Its key ideas are PagedAttention (the KV-cache lives in fixed-size blocks, so almost no memory is wasted),
continuous batching (new requests join a running batch every step) and prefix caching. From C++ I use it as a service: an OpenAI-style streaming HTTP client that measures
time-to-first-token.*

> **Status:** the C++ client is built and was tested against the repo's mock server (`mock_openai_server`); it has **not** been run against a real vLLM server (needs Linux/WSL2 and an
> NVIDIA GPU). The concepts below are standard vLLM features.

## 1. Concept

* **PagedAttention:** like virtual memory for the KV-cache. A sequence's cache is split into blocks (for example 16 tokens) that need not be contiguous; a block table maps
  logical to physical blocks. Result: waste below a few percent, versus reserving the maximum length for every request (see [09](09_kv_cache.md): 42 % vs 0.6 % in our simulation).
* **Continuous (in-flight) batching:** the scheduler decides *every iteration* which requests run; finished ones leave and waiting ones join, so the GPU stays busy.
* **Prefix caching:** identical prompt prefixes (system prompt, same picture) reuse cached blocks via reference counts.
* **Chunked prefill:** long prompts are split so they do not block decoding of other requests.
* **Quantization & kernels:** loads AWQ/GPTQ/FP8 checkpoints, FP8 KV-cache (`--kv-cache-dtype fp8`), tensor parallelism, speculative decoding.
* **API:** OpenAI-compatible HTTP (`/v1/chat/completions`) with server-sent events for streaming.

## 2. How it works here

| Piece | Code |
|---|---|
| Request builder (picture as a base64 `data:` URL, JSON escaping) | [`src/client/openai_client.hpp`](../src/client/openai_client.hpp): `chat_with_image`, `base64`, `json_escape` |
| Streaming parser (`data: {...}\n\n` events, `[DONE]`, partial chunks) | same file: the `on_data` lambda |
| Metrics: TTFT = time to the first content chunk, chunks/s ~ tokens/s | `ChatResult`, `print_chat_result` |
| Program | [`inference_c++_04_vllm_client.cpp`](../src/apps/inference_c++_04_vllm_client.cpp) (warm-up request + median of N runs) |
| Test server | [`tests/mock_openai_server.cpp`](../tests/mock_openai_server.cpp) streams a fixed sentence word by word |

## 3. Run

```powershell
# real server (Linux / WSL2):   vllm serve HuggingFaceTB/SmolVLM-256M-Instruct --dtype half --max-model-len 4096 --enable-prefix-caching
.\build\bin\inference_cpp_04_vllm_client.exe --host 127.0.0.1 --port 8000 --image input_images\image_1.jpg
# no GPU? try the mock:
.\build\bin\mock_openai_server.exe          # window 1
.\build\bin\inference_cpp_04_vllm_client.exe # window 2
```

## 4. Measured

Only against the mock server (8 chunks, 30 ms apart): client TTFT about 52 ms, stream rate about 30 chunks/s. These numbers test the client, not vLLM.

## 5. Trade-offs

* **Pros:** high throughput under many concurrent requests, strong memory efficiency, easy API, many models and quantization formats.
* **Cons:** server-class (Python + CUDA, Linux), heavier than llama.cpp for a single-user edge device, startup time, GPU required for good performance.
* **Choose it when:** you serve many users from a GPU server; not for a single embedded device.

## 6. Interview questions

**Why is naive KV-cache allocation wasteful?** Each request reserves space for the maximum possible length, and lengths differ. The unused tail and fragmentation can waste
more than half the cache memory (42 % in our simulation), limiting batch size.

**Explain continuous batching.** Static batching waits for the slowest sequence; continuous batching reschedules at each decode step so slots freed by finished requests are filled
immediately, raising throughput.

**What is TTFT vs inter-token latency vs throughput?** TTFT = request to first token (prefill-heavy); inter-token latency = gap between tokens (decode); throughput = total tokens/s
across all users. Batching raises throughput and can raise latency.

**How does prefix caching help a VLM?** Requests that share a system prompt or the same image reuse cached KV blocks and skip that prefill.

**When would you pick llama.cpp over vLLM?** Single-user edge/CPU, tiny footprint, or no CUDA. vLLM wins on multi-user GPU serving.

**How do you measure TTFT from the client?** Stream the response and time the first content event, as `chat_with_image` does; server-side metrics exclude network and queueing.

**How does a quantized model plug in?** Start the server with a checkpoint produced by AWQ/GPTQ/FP8 tools; the client does not change.

## 7. Problems met

* On Windows, `httplib.h` must be included **before** `<windows.h>` (Winsock redefinition errors otherwise) - hence `httplib_first.hpp`.
* Server-sent events can arrive split across network reads; the parser buffers until a blank line before JSON-parsing.
* Base64 of the picture makes requests large; real systems upload once or use URLs.

## 8. Say it in 30 seconds

"vLLM pages the KV-cache and batches continuously, so many users share one GPU efficiently. My C++ client streams from its OpenAI-compatible endpoint and reports TTFT and
stream rate; I tested it against a mock server and would point it at `vllm serve` on a GPU box."
