// Picks a real linear weight (and real-ish activations) from model.safetensors, or synthetic data if the file is absent.
#pragma once
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "safetensors.hpp"

namespace vlm {

struct WeightSample {
    std::string name;
    std::vector<float> w;  // [rows, cols]
    int rows = 0, cols = 0;
    std::vector<float> X;  // [n, cols] calibration + evaluation activations
    int n = 0;
    bool real_weights = false;
    bool real_acts = false;
};

// Correlated activations with a few large "outlier" channels, the shape that makes LLM quantization hard.
inline std::vector<float> synthetic_acts(int n, int cols, unsigned seed = 7) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> X(static_cast<size_t>(n) * cols);
    for (int i = 0; i < n; ++i) {
        const float common = nd(rng);
        for (int c = 0; c < cols; ++c) X[static_cast<size_t>(i) * cols + c] = 0.6f * common + 0.8f * nd(rng) * (c % 29 == 0 ? 6.f : 1.f);
    }
    return X;
}

inline WeightSample load_weight_sample(const std::filesystem::path& model_dir, const std::string& hint, int n) {
    WeightSample s;
    s.n = n;
    auto file = model_dir / "model.safetensors";
    if (!std::filesystem::exists(file)) file = model_dir / "onnx" / "model.safetensors";  // some downloads keep it in onnx/
    if (std::filesystem::exists(file)) {
        SafeTensors st(file.string());
        for (const auto& kv : st.tensors())
            if (kv.second.shape.size() == 2 && kv.first.find(hint) != std::string::npos) { s.name = kv.first; break; }
        if (!s.name.empty()) {
            const TensorInfo& ti = st.info(s.name);
            s.rows = static_cast<int>(ti.shape[0]);
            s.cols = static_cast<int>(ti.shape[1]);
            s.w = st.load_f32(s.name);
            s.real_weights = true;
            // activations entering layer 0 ~ RMS-normalised token embeddings
            for (const auto& kv : st.tensors()) {
                if (kv.first.find("embed_tokens.weight") == std::string::npos || kv.second.shape.size() != 2) continue;
                if (kv.second.shape[1] != s.cols) continue;
                std::vector<float> E = st.load_f32(kv.first);
                const int vocab = static_cast<int>(kv.second.shape[0]);
                std::mt19937 rng(11);
                s.X.resize(static_cast<size_t>(n) * s.cols);
                for (int i = 0; i < n; ++i) {
                    const float* row = &E[static_cast<size_t>(rng() % vocab) * s.cols];
                    double ms = 0;
                    for (int c = 0; c < s.cols; ++c) ms += row[c] * row[c];
                    const float inv = 1.f / std::sqrt(static_cast<float>(ms / s.cols) + 1e-6f);
                    for (int c = 0; c < s.cols; ++c) s.X[static_cast<size_t>(i) * s.cols + c] = row[c] * inv;
                }
                s.real_acts = true;
                break;
            }
        }
    }
    if (!s.real_weights) {
        s.name = "synthetic (no model.safetensors found)";
        s.rows = 576; s.cols = 576;
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.f, 0.03f);
        s.w.resize(static_cast<size_t>(s.rows) * s.cols);
        for (auto& v : s.w) v = nd(rng);
    }
    if (!s.real_acts) s.X = synthetic_acts(n, s.cols);
    return s;
}

inline void print_sample(const WeightSample& s) {
    std::printf("weight : %s  [%d x %d]  (%s weights, %s activations)\n", s.name.c_str(), s.rows, s.cols,
                s.real_weights ? "REAL" : "synthetic", s.real_acts ? "real-ish" : "synthetic");
}

}  // namespace vlm
