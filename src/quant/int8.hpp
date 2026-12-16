// INT8 quantization: symmetric per-tensor / per-channel weights, dynamic per-tensor activations (W8A8) and SmoothQuant.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vlm {

struct QInt8 {
    int rows = 0, cols = 0;
    std::vector<int8_t> q;
    std::vector<float> scale;  // 1 entry (per-tensor) or `rows` entries (per output channel)
    bool per_row() const { return static_cast<int>(scale.size()) == rows && rows > 1; }
    float scale_of(int r) const { return per_row() ? scale[r] : scale[0]; }
};

inline int8_t clamp_i8(float v) { return static_cast<int8_t>(std::max(-127.f, std::min(127.f, std::nearbyint(v)))); }

// w is [rows, cols] row-major (rows = output channels, like a PyTorch Linear weight).
inline QInt8 quantize_int8(const float* w, int rows, int cols, bool per_channel) {
    QInt8 t;
    t.rows = rows;
    t.cols = cols;
    t.q.resize(static_cast<size_t>(rows) * cols);
    if (per_channel) {
        t.scale.resize(rows);
        for (int r = 0; r < rows; ++r) {
            float amax = 0;
            for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(w[static_cast<size_t>(r) * cols + c]));
            t.scale[r] = amax > 0 ? amax / 127.f : 1.f;
            for (int c = 0; c < cols; ++c) t.q[static_cast<size_t>(r) * cols + c] = clamp_i8(w[static_cast<size_t>(r) * cols + c] / t.scale[r]);
        }
    } else {
        float amax = 0;
        for (size_t i = 0; i < t.q.size(); ++i) amax = std::max(amax, std::fabs(w[i]));
        t.scale = {amax > 0 ? amax / 127.f : 1.f};
        for (size_t i = 0; i < t.q.size(); ++i) t.q[i] = clamp_i8(w[i] / t.scale[0]);
    }
    return t;
}

inline std::vector<float> dequantize(const QInt8& t) {
    std::vector<float> w(t.q.size());
    for (int r = 0; r < t.rows; ++r)
        for (int c = 0; c < t.cols; ++c) w[static_cast<size_t>(r) * t.cols + c] = t.q[static_cast<size_t>(r) * t.cols + c] * t.scale_of(r);
    return w;
}

// Dynamic per-tensor activation quantization: x_q = round(x / s), s = max|x| / 127
struct QActs {
    std::vector<int8_t> q;
    float scale = 1.f;
};
inline QActs quantize_acts(const float* x, int n) {
    QActs a;
    float amax = 0;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    a.scale = amax > 0 ? amax / 127.f : 1.f;
    a.q.resize(n);
    for (int i = 0; i < n; ++i) a.q[i] = clamp_i8(x[i] / a.scale);
    return a;
}

// Integer GEMV with int32 accumulation, the way INT8 tensor cores do it: y = (Wq . xq) * sw * sx
inline void gemv_w8a8(const QInt8& w, const QActs& x, float* y) {
    for (int r = 0; r < w.rows; ++r) {
        int32_t acc = 0;
        const int8_t* wr = &w.q[static_cast<size_t>(r) * w.cols];
        for (int c = 0; c < w.cols; ++c) acc += static_cast<int32_t>(wr[c]) * x.q[c];
        y[r] = static_cast<float>(acc) * w.scale_of(r) * x.scale;
    }
}

// SmoothQuant: s_c = max|x_c|^a / max|w_c|^(1-a); x' = x / s, W' = W * s (mathematically identical layer output,
// but activation outlier channels are moved into the weights where they are cheaper to quantize).
inline std::vector<float> smooth_scales(const std::vector<float>& act_absmax, const float* w, int rows, int cols, float alpha) {
    std::vector<float> s(cols, 1.f);
    for (int c = 0; c < cols; ++c) {
        float wmax = 0;
        for (int r = 0; r < rows; ++r) wmax = std::max(wmax, std::fabs(w[static_cast<size_t>(r) * cols + c]));
        const float a = std::max(act_absmax[c], 1e-5f), b = std::max(wmax, 1e-5f);
        s[c] = std::pow(a, alpha) / std::pow(b, 1.f - alpha);
    }
    return s;
}

}  // namespace vlm
