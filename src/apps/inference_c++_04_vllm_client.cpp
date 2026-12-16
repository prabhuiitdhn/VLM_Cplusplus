// INFERENCE WAY 4 - vLLM (server) from C++.
// vLLM is a Python/CUDA serving engine (PagedAttention, continuous batching, prefix caching, AWQ/GPTQ/FP8 kernels).
// From C++ you use it the way production systems do: as a service over its OpenAI-compatible HTTP API.
//
// Start the server (Linux or WSL2 with an NVIDIA GPU; vLLM does not run natively on Windows):
//   vllm serve HuggingFaceTB/SmolVLM-256M-Instruct --dtype half --max-model-len 4096 --enable-prefix-caching
//   # quantized checkpoints made by AWQ/GPTQ:   --quantization awq|gptq     KV-cache in FP8 (Ada+):  --kv-cache-dtype fp8
//   (WSL2 forwards localhost, so this client can run on Windows.)
//
//   inference_cpp_04_vllm_client [--host 127.0.0.1] [--port 8000] [--model HuggingFaceTB/SmolVLM-256M-Instruct]
//                                [--image x.jpg] [--prompt "..."] [--max-new 64] [--runs 3]
#include <cstdio>
#include <vector>

#include "../client/openai_client.hpp"
#include "../core/args.hpp"

int main(int argc, char** argv) try {
    vlm::Args a(argc, argv);
    const std::string host = a.get("host", "127.0.0.1"), model = a.get("model", "HuggingFaceTB/SmolVLM-256M-Instruct");
    const int port = a.geti("port", 8000), runs = a.geti("runs", 3);
    std::vector<double> ttft, rate;
    vlm::ChatResult last;
    for (int i = 0; i < runs + 1; ++i) {  // first request warms up kernels / prefix cache
        last = vlm::chat_with_image(host, port, model, a.get("image"), a.get("prompt", "Describe this image in one sentence."), a.geti("max-new", 64));
        if (!last.error.empty()) break;
        if (i > 0) { ttft.push_back(last.ttft_ms); rate.push_back(last.chunks_per_s()); }
    }
    vlm::print_chat_result("vLLM (OpenAI API, streaming)", last);
    if (!ttft.empty()) std::printf("median TTFT %.1f ms | median stream rate %.1f chunks/s over %zu runs\n", vlm::summarize(ttft).median, vlm::summarize(rate).median, ttft.size());
    return last.error.empty() ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
