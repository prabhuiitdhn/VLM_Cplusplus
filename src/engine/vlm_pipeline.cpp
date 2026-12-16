#include "vlm_pipeline.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "../core/prompt.hpp"

namespace vlm {

int64_t argmax(const std::vector<float>& logits) {
    return std::max_element(logits.begin(), logits.end()) - logits.begin();
}

VlmPipeline::VlmPipeline(const std::filesystem::path& model_dir, std::unique_ptr<IVisionEncoder> encoder, const OrtOptions& ort)
    : cfg_(load_vlm_config(model_dir)),
      tok_(Tokenizer::from_file((model_dir / "tokenizer.json").string())),
      encoder_(std::move(encoder)) {
    if (cfg_.image_token_id < 0) cfg_.image_token_id = tok_.token_to_id("<image>");
    if (cfg_.image_token_id < 0) throw std::runtime_error("cannot find the <image> token id");
    decoder_ = std::make_unique<OrtDecoder>(ort, cfg_);
}

GenerateResult VlmPipeline::generate(const ImageU8& image, const std::string& prompt, const GenerateOptions& opt) {
    GenerateResult res;
    RunMetrics& m = res.metrics;
    m.label = std::string("vision=") + encoder_->name();
    Timer total;

    // 1) image -> pixels -> image features
    Timer t;
    PixelInput px = preprocess(image, cfg_.image_size, cfg_.image_mean, cfg_.image_std);
    m.preprocess_ms = t.ms();
    t.reset();
    ImageFeatures feats = encoder_->encode(px);
    m.vision_ms = t.ms();

    // 2) prompt ids -> embeddings, then overwrite the <image> positions with the vision features
    t.reset();
    std::vector<int64_t> ids = vlm_prompt_ids(tok_, cfg_, prompt);
    std::vector<float> embeds = decoder_->embed(ids);
    const int64_t hidden = decoder_->hidden();
    if (feats.dim != hidden) throw std::runtime_error("vision feature dim != decoder hidden size");
    int64_t k = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != cfg_.image_token_id) continue;
        if (k >= feats.tokens) throw std::runtime_error("more <image> tokens in the prompt than image features");
        std::memcpy(&embeds[i * hidden], &feats.data[k * hidden], hidden * sizeof(float));
        ++k;
    }
    if (k != feats.tokens) throw std::runtime_error("image token count (" + std::to_string(k) + ") != features (" +
                                                    std::to_string(feats.tokens) + ")");

    // 3) prefill: one pass over the whole prompt fills the KV-cache and gives the first token
    decoder_->reset();
    std::vector<float> logits = decoder_->forward(embeds.data(), static_cast<int64_t>(ids.size()));
    m.prefill_ms = t.ms();
    m.prompt_tokens = static_cast<int>(ids.size());
    if (opt.after_prefill) opt.after_prefill(*decoder_);

    std::vector<int64_t> stop = opt.stop_ids;
    if (stop.empty()) stop.push_back(tok_.token_to_id("<end_of_utterance>"));

    int64_t next = argmax(logits);
    m.ttft_ms = total.ms();
    res.ids.push_back(next);
    if (opt.on_token) opt.on_token(next);

    // 4) decode: one token in, one token out, KV-cache grows by one position each step
    Timer dt;
    while (static_cast<int>(res.ids.size()) < opt.max_new_tokens &&
           std::find(stop.begin(), stop.end(), next) == stop.end()) {
        std::vector<float> e = decoder_->embed({next});
        logits = decoder_->forward(e.data(), 1);
        next = argmax(logits);
        res.ids.push_back(next);
        if (opt.on_token) opt.on_token(next);
    }
    m.decode_ms = dt.ms();
    m.new_tokens = static_cast<int>(res.ids.size());
    m.peak_mb = peak_rss_mb();
    res.text = tok_.decode(res.ids, true);
    return res;
}

}  // namespace vlm
