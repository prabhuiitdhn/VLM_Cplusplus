// Model/processor configuration read from the local HF folder (config.json, preprocessor_config.json, ...).
#pragma once
#include <cstdint>
#include <filesystem>
#include <string>

namespace vlm {

struct VlmConfig {
    // text decoder (needed for KV-cache shapes and math)
    int layers = 30, heads = 9, kv_heads = 3, head_dim = 64, hidden = 576, vocab = 49280;
    // image side
    int image_size = 512;
    int image_seq_len = 64;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
    int64_t image_token_id = -1;  // filled from the tokenizer when not in config.json
};

VlmConfig load_vlm_config(const std::filesystem::path& model_dir);

}  // namespace vlm
