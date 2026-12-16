// INFERENCE WAY 5 - TensorRT-LLM (server) from C++.
// TensorRT-LLM compiles the LLM into optimized TensorRT engines (fused attention, in-flight batching, paged KV-cache,
// FP8 / INT4-AWQ / INT8-SmoothQuant kernels). It needs Linux + an Ampere-or-newer GPU (sm_80+); a Turing T1200 is NOT supported.
// From C++ you consume it through `trtllm-serve` (OpenAI-compatible) or Triton's OpenAI frontend, exactly like vLLM.
//
// Server side (Linux/WSL2, Ampere+), PyTorch backend of recent TensorRT-LLM releases:
//   trtllm-serve HuggingFaceTB/SmolVLM-256M-Instruct --backend pytorch --host 0.0.0.0 --port 8001
//   # engine-based flow:  trtllm-build --checkpoint_dir <ckpt> --output_dir <engine> --use_paged_context_fmha enable
//   #                     --kv_cache_type paged ...   (quantize first with TensorRT-Model-Optimizer: fp8 / int4_awq / int8_sq)
// Supported multimodal models change between releases - check the TensorRT-LLM "support matrix" for SmolVLM/Idefics3.
//
//   inference_cpp_05_trtllm_client [--host 127.0.0.1] [--port 8001] [--model <name used by the server>] [--image x.jpg]
#include <cstdio>

#include "../client/openai_client.hpp"
#include "../core/args.hpp"

int main(int argc, char** argv) try {
    vlm::Args a(argc, argv);
    auto r = vlm::chat_with_image(a.get("host", "127.0.0.1"), a.geti("port", 8001), a.get("model", "HuggingFaceTB/SmolVLM-256M-Instruct"),
                                  a.get("image"), a.get("prompt", "Describe this image in one sentence."), a.geti("max-new", 64));
    vlm::print_chat_result("TensorRT-LLM (OpenAI API, streaming)", r);
    return r.error.empty() ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
