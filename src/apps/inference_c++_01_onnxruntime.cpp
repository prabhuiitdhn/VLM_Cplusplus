// INFERENCE WAY 1 - ONNX Runtime (CPU or CUDA EP), fp32 / int8 / q4 graphs.
// The reference implementation: every other file is compared against this one.
//
//   inference_cpp_01_onnxruntime --model-dir models/SmolVLM-256M-Instruct [--image x.jpg] [--prompt "..."]
//        [--variant _uint8|_q4] [--cuda] [--threads 4] [--max-new 48] [--runs 3] [--show-prompt]
#include <algorithm>
#include <cstdio>
#include <vector>

#include "../core/args.hpp"
#include "../core/prompt.hpp"
#include "../engine/vlm_pipeline.hpp"

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    vlm::OrtOptions ort;
    ort.model_dir = args.get("model-dir", "models/SmolVLM-256M-Instruct");
    ort.variant = args.get("variant", "");
    ort.cuda = args.has("cuda");
    ort.threads = args.geti("threads", 0);

    vlm::ImageU8 image = args.has("image") ? vlm::load_image(args.get("image")) : vlm::make_test_image();
    const std::string prompt = args.get("prompt", "Describe this image in one sentence.");

    vlm::VlmPipeline pipe(ort.model_dir, vlm::make_ort_vision_encoder(ort), ort);
    if (args.has("show-prompt")) {
        auto ids = vlm::vlm_prompt_ids(pipe.tokenizer(), pipe.config(), prompt);
        std::printf("prompt tokens: %zu (expect image tokens = %d)  image_token_id=%lld\nfirst ids:", ids.size(), pipe.config().image_seq_len,
                    static_cast<long long>(pipe.config().image_token_id));
        for (size_t i = 0; i < ids.size() && i < 8; ++i) std::printf(" %lld", static_cast<long long>(ids[i]));
        std::printf("\nlast ids :");
        for (size_t i = ids.size() > 8 ? ids.size() - 8 : 0; i < ids.size(); ++i) std::printf(" %lld", static_cast<long long>(ids[i]));
        std::printf("\ndecoded tail: %s\n\n", pipe.tokenizer().decode({ids.end() - std::min<size_t>(ids.size(), 14), ids.end()}, false).c_str());
    }
    vlm::GenerateOptions gen;
    gen.max_new_tokens = args.geti("max-new", 48);

    pipe.generate(image, prompt, gen);  // warm-up: allocator, kernels, caches

    const int runs = args.geti("runs", 3);
    std::vector<double> ttft, tps;
    vlm::GenerateResult last;
    for (int r = 0; r < runs; ++r) {
        last = pipe.generate(image, prompt, gen);
        ttft.push_back(last.metrics.ttft_ms);
        tps.push_back(last.metrics.decode_tps());
    }
    last.metrics.label = std::string("onnxruntime ") + (ort.cuda ? "CUDA" : "CPU") + " variant='" + ort.variant + "'";
    last.metrics.print();
    auto a = vlm::summarize(ttft), b = vlm::summarize(tps);
    std::printf("TTFT median/p95 over %d runs: %.1f / %.1f ms   decode median: %.1f tok/s\n", runs, a.median, a.p95, b.median);
    std::printf("KV-cache size at end: %.2f MB\n", pipe.decoder().kv_bytes() / 1048576.0);
    std::printf("\nTEXT: %s\n", last.text.c_str());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    if (std::string(e.what()).find("ConvInteger") != std::string::npos)
        std::fprintf(stderr, "hint: the CPU provider cannot run the *_int8 graphs. Use --variant _uint8 or --variant _q4 instead.\n");
    return 1;
}
