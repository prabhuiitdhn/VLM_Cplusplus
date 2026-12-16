// KV-cache math, fake-quantization (to measure accuracy impact) and a paged-allocator simulator.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace vlm {

// 2 (K and V) * layers * kv_heads * head_dim * bytes
inline double kv_bytes_per_token(int layers, int kv_heads, int head_dim, double bytes_per_elem) {
    return 2.0 * layers * kv_heads * head_dim * bytes_per_elem;
}

enum class KvQuantMode { PerToken, PerChannel };

// Quantize then immediately dequantize `bits`-bit asymmetric values in place (min/max per group).
// Tensor layout is [heads, seq, head_dim]. KIVI-style recipe: K per-channel, V per-token.
inline void fake_quant_kv(float* data, int heads, int seq, int head_dim, int bits, KvQuantMode mode) {
    const float levels = static_cast<float>((1 << bits) - 1);
    auto apply = [&](float* base, int count, size_t stride) {
        float mn = base[0], mx = base[0];
        for (int i = 1; i < count; ++i) { mn = std::min(mn, base[i * stride]); mx = std::max(mx, base[i * stride]); }
        const float scale = (mx - mn) / levels > 0 ? (mx - mn) / levels : 1.f;
        for (int i = 0; i < count; ++i) {
            float q = std::nearbyint((base[i * stride] - mn) / scale);
            q = std::max(0.f, std::min(levels, q));
            base[i * stride] = q * scale + mn;
        }
    };
    for (int h = 0; h < heads; ++h) {
        float* head = data + static_cast<size_t>(h) * seq * head_dim;
        if (mode == KvQuantMode::PerToken) {
            for (int t = 0; t < seq; ++t) apply(head + static_cast<size_t>(t) * head_dim, head_dim, 1);
        } else {
            for (int d = 0; d < head_dim; ++d) apply(head + d, seq, head_dim);
        }
    }
}

// ---- paged KV-cache (vLLM PagedAttention idea) ----------------------------------------------------
class BlockAllocator {
public:
    explicit BlockAllocator(int num_blocks) : ref_(num_blocks, 0) {
        for (int i = num_blocks - 1; i >= 0; --i) free_.push_back(i);
    }
    int allocate() {
        if (free_.empty()) return -1;
        int b = free_.back();
        free_.pop_back();
        ref_[b] = 1;
        return b;
    }
    void share(int b) { ++ref_[b]; }  // prefix caching: several sequences point at the same block
    void release(int b) {
        if (--ref_[b] == 0) free_.push_back(b);
    }
    int free_blocks() const { return static_cast<int>(free_.size()); }
    int total_blocks() const { return static_cast<int>(ref_.size()); }

private:
    std::vector<int> free_, ref_;
};

struct PagingReport {
    double contiguous_mb = 0, paged_mb = 0, used_mb = 0;
    double contiguous_waste_pct = 0, paged_waste_pct = 0;
    int blocks_with_prefix_sharing = 0, blocks_without = 0;
};

// Compare "reserve max_len per request" with block-wise allocation for a random batch of requests.
// `shared_prefix` tokens (e.g. system prompt) are stored once when prefix caching is on.
inline PagingReport simulate_paging(int num_requests, int max_len, int block_size, double bytes_per_token, int shared_prefix,
                                    unsigned seed = 1) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> len_dist(std::max(shared_prefix + 1, 16), max_len);
    PagingReport r;
    long long used_tokens = 0, paged_tokens = 0;
    const int prefix_blocks = (shared_prefix + block_size - 1) / block_size;
    for (int i = 0; i < num_requests; ++i) {
        int len = len_dist(rng);
        used_tokens += len;
        int blocks = (len + block_size - 1) / block_size;
        r.blocks_without += blocks;
        r.blocks_with_prefix_sharing += blocks - prefix_blocks + (i == 0 ? prefix_blocks : 0);
        paged_tokens += static_cast<long long>(blocks) * block_size;
    }
    const double mb = 1.0 / (1024.0 * 1024.0);
    r.contiguous_mb = static_cast<double>(num_requests) * max_len * bytes_per_token * mb;
    r.paged_mb = paged_tokens * bytes_per_token * mb;
    r.used_mb = used_tokens * bytes_per_token * mb;
    r.contiguous_waste_pct = 100.0 * (1.0 - r.used_mb / r.contiguous_mb);
    r.paged_waste_pct = 100.0 * (1.0 - r.used_mb / r.paged_mb);
    return r;
}

}  // namespace vlm
