// INFERENCE WAY 9 - KV-cache optimisation lab.
//   A) KV-cache size math (dtype, GQA vs MHA, sequence length, batch)
//   B) paged allocation + prefix sharing vs "reserve max length" (the vLLM PagedAttention idea)
//   C) quantized KV-cache (8-bit / 4-bit, K per-channel & V per-token): effect on real generated tokens (needs ONNX models)
//
//   inference_cpp_09_kv_cache [--model-dir models/SmolVLM-256M-Instruct] [--image x.jpg] [--no-model]
#include <cstdio>
#include <filesystem>

#include "../core/args.hpp"
#include "../core/config.hpp"
#include "../engine/vlm_pipeline.hpp"
#include "../quant/kvcache.hpp"

namespace {

void part_a(const vlm::VlmConfig& c) {
    std::printf("== A) KV-cache size  (layers=%d, heads=%d, kv_heads=%d, head_dim=%d)\n", c.layers, c.heads, c.kv_heads, c.head_dim);
    std::printf("bytes/token: fp32 %.0f  fp16 %.0f  int8/fp8 %.0f  int4 %.0f   (K and V, all layers)\n",
                vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 4), vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 2),
                vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 1), vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 0.5));
    std::printf("GQA saves %.1fx vs full multi-head attention (%d kv heads instead of %d)\n", static_cast<double>(c.heads) / c.kv_heads, c.kv_heads, c.heads);
    std::printf("\n%10s %8s | %10s %10s %10s %10s   (MB)\n", "seq_len", "batch", "fp32", "fp16", "int8", "int4");
    for (int batch : {1, 8})
        for (int seq : {256, 1024, 4096, 16384})
            std::printf("%10d %8d | %10.1f %10.1f %10.1f %10.1f\n", seq, batch,
                        batch * seq * vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 4) / 1048576.0,
                        batch * seq * vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 2) / 1048576.0,
                        batch * seq * vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 1) / 1048576.0,
                        batch * seq * vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 0.5) / 1048576.0);
    std::printf("Decode reads the whole cache every step, so cache bytes also set tokens/s on long prompts (memory-bound).\n");
}

void part_b(const vlm::VlmConfig& c) {
    std::printf("\n== B) paged KV-cache (64 requests, max_len 2048, block 16 tokens, fp16)\n");
    const double bpt = vlm::kv_bytes_per_token(c.layers, c.kv_heads, c.head_dim, 2);
    auto r = vlm::simulate_paging(64, 2048, 16, bpt, 320);  // 320 = shared system prompt + image tokens
    std::printf("reserve-max-length : %8.1f MB  (%.0f%% of it is wasted)\n", r.contiguous_mb, r.contiguous_waste_pct);
    std::printf("paged blocks       : %8.1f MB  (%.1f%% internal fragmentation)\n", r.paged_mb, r.paged_waste_pct);
    std::printf("blocks used        : %d  ->  %d with prefix sharing (%.0f%% fewer)\n", r.blocks_without, r.blocks_with_prefix_sharing,
                100.0 * (r.blocks_without - r.blocks_with_prefix_sharing) / r.blocks_without);
}

void part_c(const std::filesystem::path& dir, const vlm::ImageU8& img, const std::string& prompt) {
    std::printf("\n== C) quantized KV-cache on real generation (K per-channel, V per-token, applied after prefill)\n");
    vlm::OrtOptions ort;
    ort.model_dir = dir;
    vlm::VlmPipeline pipe(dir, vlm::make_ort_vision_encoder(ort), ort);
    vlm::GenerateOptions base_opt;
    base_opt.max_new_tokens = 40;
    auto base = pipe.generate(img, prompt, base_opt);
    std::printf("baseline (fp32 cache): %s\n", base.text.c_str());
    std::printf("%-10s %14s %14s %s\n", "KV bits", "cache MB", "first diverge", "text");
    for (int bits : {8, 6, 4, 3}) {
        vlm::GenerateOptions o = base_opt;
        double mb = 0;
        o.after_prefill = [&](vlm::OrtDecoder& dec) {
            for (auto& v : dec.kv_views()) {
                const bool is_key = v.name.find(".key") != std::string::npos;
                vlm::fake_quant_kv(v.data, static_cast<int>(v.heads), static_cast<int>(v.seq), static_cast<int>(v.head_dim), bits,
                                   is_key ? vlm::KvQuantMode::PerChannel : vlm::KvQuantMode::PerToken);
            }
            mb = dec.kv_bytes() / 1048576.0 * bits / 32.0;  // what the cache would occupy if stored at `bits`
        };
        auto r = pipe.generate(img, prompt, o);
        size_t k = 0;
        while (k < r.ids.size() && k < base.ids.size() && r.ids[k] == base.ids[k]) ++k;
        std::printf("%-10d %14.2f %14s %s\n", bits, mb, k == base.ids.size() && k == r.ids.size() ? "none" : std::to_string(k).c_str(), r.text.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    const std::filesystem::path dir = args.get("model-dir", "models/SmolVLM-256M-Instruct");
    vlm::VlmConfig cfg = vlm::load_vlm_config(dir);
    part_a(cfg);
    part_b(cfg);
    if (args.has("no-model") || !std::filesystem::exists(dir / "onnx" / "decoder_model_merged.onnx")) {
        std::printf("\n(part C skipped: ONNX models not found in %s)\n", (dir / "onnx").string().c_str());
        return 0;
    }
    vlm::ImageU8 img = args.has("image") ? vlm::load_image(args.get("image")) : vlm::make_test_image();
    part_c(dir, img, args.get("prompt", "Describe this image in one sentence."));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
