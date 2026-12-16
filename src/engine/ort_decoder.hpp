// Token embedding + merged decoder (with KV-cache) running on ONNX Runtime.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "../core/config.hpp"
#include "ort_vision_encoder.hpp"  // OrtOptions

namespace vlm {

// Mutable view of one cached K or V tensor, used by the KV-cache experiments.
struct KvView {
    std::string name;
    float* data;
    int64_t heads, seq, head_dim;
    int64_t numel() const { return heads * seq * head_dim; }
};

class OrtDecoder {
public:
    OrtDecoder(const OrtOptions& opt, const VlmConfig& cfg);
    ~OrtDecoder();

    std::vector<float> embed(const std::vector<int64_t>& ids);  // [T, hidden]
    void reset();                                               // empty KV-cache
    // Feed T new embeddings (prefill when T>1, decode step when T==1); returns logits of the last position.
    std::vector<float> forward(const float* embeds, int64_t T);

    int64_t past_len() const;
    std::vector<KvView> kv_views();   // in-place access to the current cache (fp32 only)
    size_t kv_bytes() const;          // measured size of the current cache
    int hidden() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vlm
