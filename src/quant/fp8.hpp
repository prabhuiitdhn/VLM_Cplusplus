// FP8 formats (E4M3 for weights/activations, E5M2 for gradients) implemented in software.
// Turing GPUs (T1200) have no FP8 units - this shows the numerics that Hopper/Ada/Blackwell do in hardware.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vlm {

struct Fp8Format {
    int exp_bits, man_bits, bias;
    bool has_inf;  // E5M2 follows IEEE (inf/nan), E4M3 "fn" has no inf and a single NaN pattern
    float max_finite;
};

inline const Fp8Format& e4m3() { static const Fp8Format f{4, 3, 7, false, 448.f}; return f; }
inline const Fp8Format& e5m2() { static const Fp8Format f{5, 2, 15, true, 57344.f}; return f; }

inline float fp8_decode(uint8_t code, const Fp8Format& f) {
    const int sign = code >> 7;
    const int e = (code >> f.man_bits) & ((1 << f.exp_bits) - 1);
    const int m = code & ((1 << f.man_bits) - 1);
    const int e_max = (1 << f.exp_bits) - 1;
    float v;
    if (f.has_inf && e == e_max) v = m ? NAN : INFINITY;
    else if (!f.has_inf && e == e_max && m == (1 << f.man_bits) - 1) v = NAN;
    else if (e == 0) v = std::ldexp(static_cast<float>(m), 1 - f.bias - f.man_bits);                      // subnormal
    else v = std::ldexp(1.f + static_cast<float>(m) / (1 << f.man_bits), e - f.bias);                  // normal
    return sign ? -v : v;
}

// Round-to-nearest-even into the 128 non-negative codes, saturating at max_finite (what real FP8 casts do).
inline uint8_t fp8_encode(float x, const Fp8Format& f) {
    if (std::isnan(x)) return 0x7F;
    const uint8_t sign = std::signbit(x) ? 0x80 : 0;
    float a = std::min(std::fabs(x), f.max_finite);
    int best = 0;
    float best_err = INFINITY;
    for (int code = 0; code < 128; ++code) {
        float v = fp8_decode(static_cast<uint8_t>(code), f);
        if (std::isnan(v) || std::isinf(v)) continue;
        float err = std::fabs(v - a);
        if (err < best_err || (err == best_err && (code & 1) == 0)) { best_err = err; best = code; }
    }
    return static_cast<uint8_t>(sign | best);
}

struct Fp8Tensor {
    std::vector<uint8_t> codes;
    float scale = 1.f;  // x ~= decode(code) * scale (per-tensor scaling maps absmax to the format's max)
};

inline Fp8Tensor fp8_quantize(const float* x, size_t n, const Fp8Format& f) {
    Fp8Tensor t;
    float amax = 0;
    for (size_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    t.scale = amax > 0 ? amax / f.max_finite : 1.f;
    t.codes.resize(n);
    for (size_t i = 0; i < n; ++i) t.codes[i] = fp8_encode(x[i] / t.scale, f);
    return t;
}

inline std::vector<float> fp8_dequantize(const Fp8Tensor& t, const Fp8Format& f) {
    std::array<float, 256> lut;
    for (int c = 0; c < 256; ++c) lut[c] = fp8_decode(static_cast<uint8_t>(c), f);
    std::vector<float> x(t.codes.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = lut[t.codes[i]] * t.scale;
    return x;
}

}  // namespace vlm
