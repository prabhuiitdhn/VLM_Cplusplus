// INFERENCE WAY 3 - llama.cpp (C++ API + libmtmd for the vision tower), GGUF models, quantized weights and quantized KV-cache.
//
// This file is NOT part of the main build. It has its own, independent project in llamacpp/ (own compiler, own build folder):
//      powershell -ExecutionPolicy Bypass -File llamacpp\setup_llamacpp.ps1     (once: portable GCC + llama.cpp source)
//      llamacpp\build_llamacpp.bat                                              (builds llama.cpp and this program)
// See llamacpp\README.md for getting the two GGUF model files (download them, or convert the SmolVLM weights yourself).
//
//   inference_cpp_03_llamacpp --model <model>.gguf --mmproj <mmproj>.gguf
//        [--image x.jpg] [--prompt "..."] [--ngl 0] [--threads 4] [--max-new 48] [--kv-k f16|q8_0|q4_0] [--kv-v f16|q8_0|q4_0] [--no-fa]
//
// llama.cpp's C API moves fast; this follows llama.h + mtmd.h/mtmd-helper.h as of Dec 2026
// (llama_model_load_from_file, llama_sampler_*, mtmd_tokenize, mtmd_helper_eval_chunks).
// KV-cache quantization of V requires flash attention (enabled below).
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include "../core/args.hpp"
#include "../core/image.hpp"
#include "../core/metrics.hpp"

namespace {
ggml_type kv_type(const std::string& s) {
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "f32") return GGML_TYPE_F32;
    return GGML_TYPE_F16;
}
}  // namespace

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    const std::string model_path = args.get("model"), mmproj_path = args.get("mmproj");
    if (model_path.empty() || mmproj_path.empty()) {
        std::fprintf(stderr, "usage: --model <gguf> --mmproj <mmproj gguf> [--image ...]\n");
        return 2;
    }
    std::string image_path = args.get("image");
    if (image_path.empty()) { image_path = "llamacpp_test_image.png"; vlm::save_png(image_path, vlm::make_test_image()); }
    const std::string user_prompt = args.get("prompt", "Describe this image in one sentence.");
    const int max_new = args.geti("max-new", 48), threads = args.geti("threads", 4);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = args.geti("ngl", 0);
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) throw std::runtime_error("cannot load " + model_path);
    const llama_vocab* vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = args.has("no-fa") ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;  // quantized V-cache needs it
    cp.type_k = kv_type(args.get("kv-k", "f16"));
    cp.type_v = kv_type(args.get("kv-v", "f16"));
    llama_context* lctx = llama_init_from_model(model, cp);
    if (!lctx) throw std::runtime_error("cannot create llama context");

    mtmd_context_params mtp = mtmd_context_params_default();
    mtp.use_gpu = mp.n_gpu_layers > 0;
    mtp.n_threads = threads;
    mtmd_context* mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mtp);
    if (!mctx) throw std::runtime_error("cannot load mmproj " + mmproj_path);

    // SmolVLM chat format; mtmd replaces the media marker with <fake_token_around_image><global-img><image>... itself
    const std::string prompt = std::string("<|im_start|>User:") + mtmd_default_marker() + user_prompt + "<end_of_utterance>\nAssistant:";

    auto run_once = [&](bool print) {
        llama_memory_clear(llama_get_memory(lctx), true);
        vlm::Timer total;
        mtmd_helper_bitmap_wrapper img = mtmd_helper_bitmap_init_from_file(mctx, image_path.c_str(), /*placeholder=*/false,
                                                                           mtmd_helper_init_opt_default());
        mtmd_bitmap* bmp = img.bitmap;
        if (!bmp) throw std::runtime_error("cannot read image " + image_path);
        mtmd_input_text txt{};
        txt.text = prompt.c_str();
        txt.text_len = prompt.size();
        txt.add_special = true;
        txt.parse_special = true;
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const mtmd_bitmap* bitmaps[] = {bmp};
        if (mtmd_tokenize(mctx, chunks, &txt, bitmaps, 1) != 0) throw std::runtime_error("mtmd_tokenize failed");

        llama_pos n_past = 0;
        // encodes the image with the vision tower and decodes image+text chunks into the KV-cache (prefill)
        if (mtmd_helper_eval_chunks(mctx, lctx, chunks, 0, 0, cp.n_batch, /*logits_last=*/true, &n_past) != 0)
            throw std::runtime_error("mtmd_helper_eval_chunks failed");
        const double prefill_ms = total.ms();

        llama_sampler* smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        std::string text;
        int n_new = 0;
        double ttft = 0;
        vlm::Timer dec;
        for (; n_new < max_new; ++n_new) {
            llama_token tok = llama_sampler_sample(smpl, lctx, -1);
            if (n_new == 0) { ttft = total.ms(); dec.reset(); }
            if (llama_vocab_is_eog(vocab, tok)) break;
            char buf[256];
            int len = llama_token_to_piece(vocab, tok, buf, sizeof buf, 0, true);
            if (len > 0) text.append(buf, len);
            llama_batch b = llama_batch_get_one(&tok, 1);
            if (llama_decode(lctx, b) != 0) break;
        }
        const double decode_ms = dec.ms();
        if (print) {
            vlm::RunMetrics m;
            m.label = "llama.cpp  K=" + args.get("kv-k", "f16") + " V=" + args.get("kv-v", "f16") + "  " + model_path;
            m.prefill_ms = prefill_ms; m.ttft_ms = ttft; m.decode_ms = decode_ms; m.new_tokens = n_new; m.prompt_tokens = n_past;
            m.peak_mb = vlm::peak_rss_mb();
            m.print();
            std::printf("(vision encode is included in prefill; llama.cpp does not time it separately here)\n\nTEXT: %s\n", text.c_str());
        }
        llama_sampler_free(smpl);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
    };
    run_once(false);  // warm-up
    run_once(true);

    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
