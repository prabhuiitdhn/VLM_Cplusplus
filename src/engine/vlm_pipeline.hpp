// Ties tokenizer + preprocessing + vision encoder + decoder together: the VLM generate loop lives here.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../core/config.hpp"
#include "../core/metrics.hpp"
#include "../core/tokenizer.hpp"
#include "ort_decoder.hpp"
#include "vision_encoder.hpp"

namespace vlm {

struct GenerateOptions {
    int max_new_tokens = 64;
    std::vector<int64_t> stop_ids;                      // empty -> <end_of_utterance> from the tokenizer
    std::function<void(int64_t)> on_token;              // streaming callback
    std::function<void(OrtDecoder&)> after_prefill;    // hook used by the KV-cache experiments
};

struct GenerateResult {
    std::vector<int64_t> ids;
    std::string text;
    RunMetrics metrics;
};

class VlmPipeline {
public:
    VlmPipeline(const std::filesystem::path& model_dir, std::unique_ptr<IVisionEncoder> encoder, const OrtOptions& ort);

    GenerateResult generate(const ImageU8& image, const std::string& prompt, const GenerateOptions& opt = {});

    const VlmConfig& config() const { return cfg_; }
    const Tokenizer& tokenizer() const { return tok_; }
    OrtDecoder& decoder() { return *decoder_; }
    IVisionEncoder& encoder() { return *encoder_; }

private:
    VlmConfig cfg_;
    Tokenizer tok_;
    std::unique_ptr<IVisionEncoder> encoder_;
    std::unique_ptr<OrtDecoder> decoder_;
};

int64_t argmax(const std::vector<float>& logits);

}  // namespace vlm
