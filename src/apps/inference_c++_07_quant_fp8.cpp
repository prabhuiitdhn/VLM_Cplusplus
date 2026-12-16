// INFERENCE WAY 7 - FP8 (E4M3 / E5M2) numerics lab.
// Real FP8 matmul needs Ada/Hopper/Blackwell (sm_89+). Your T1200 is Turing (sm_75), so this emulates the formats in C++
// to show what FP8 weights/activations/KV-cache do to accuracy, and how FP8 compares with INT8 at the same 1 byte.
//
//   inference_cpp_07_quant_fp8 [--model-dir models/SmolVLM-256M-Instruct] [--tensor ...]
#include <cmath>
#include <cstdio>

#include "../core/args.hpp"
#include "../quant/fp8.hpp"
#include "../quant/int8.hpp"
#include "../quant/weights.hpp"

namespace {
double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - b[i]) * (a[i] - b[i]); den += a[i] * a[i]; }
    return std::sqrt(num / den);
}
}  // namespace

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    auto s = vlm::load_weight_sample(args.get("model-dir", "models/SmolVLM-256M-Instruct"),
                                     args.get("tensor", "layers.0.mlp.down_proj.weight"), 16);
    vlm::print_sample(s);

    std::printf("\nE4M3 values just above 1.0: ");
    for (int code = 0x38; code < 0x38 + 6; ++code) std::printf("%g ", vlm::fp8_decode(static_cast<uint8_t>(code), vlm::e4m3()));
    std::printf("\nE4M3 max=%g  E5M2 max=%g  (E5M2 trades 1 mantissa bit for range)\n", vlm::e4m3().max_finite, vlm::e5m2().max_finite);

    auto q43 = vlm::fp8_quantize(s.w.data(), s.w.size(), vlm::e4m3());
    auto q52 = vlm::fp8_quantize(s.w.data(), s.w.size(), vlm::e5m2());
    auto i8t = vlm::quantize_int8(s.w.data(), s.rows, s.cols, false);
    auto i8c = vlm::quantize_int8(s.w.data(), s.rows, s.cols, true);
    std::printf("\n[weights, 1 byte/element] relative error\n");
    std::printf("  FP8 E4M3 (per-tensor scale) : %.4f%%\n", 100 * rel_err(s.w, vlm::fp8_dequantize(q43, vlm::e4m3())));
    std::printf("  FP8 E5M2 (per-tensor scale) : %.4f%%\n", 100 * rel_err(s.w, vlm::fp8_dequantize(q52, vlm::e5m2())));
    std::printf("  INT8 per-tensor             : %.4f%%\n", 100 * rel_err(s.w, vlm::dequantize(i8t)));
    std::printf("  INT8 per-channel            : %.4f%%\n", 100 * rel_err(s.w, vlm::dequantize(i8c)));

    // heavy-tailed data: FP8's exponent handles outliers that break per-tensor INT8
    std::vector<float> heavy(s.w);
    for (size_t i = 0; i < heavy.size(); i += 997) heavy[i] *= 40.f;
    auto h43 = vlm::fp8_quantize(heavy.data(), heavy.size(), vlm::e4m3());
    auto h8 = vlm::quantize_int8(heavy.data(), s.rows, s.cols, false);
    std::printf("\n[heavy-tailed copy (rare 40x outliers)]\n  FP8 E4M3: %.4f%%   INT8 per-tensor: %.4f%%\n",
                100 * rel_err(heavy, vlm::fp8_dequantize(h43, vlm::e4m3())), 100 * rel_err(heavy, vlm::dequantize(h8)));
    std::printf("\nTakeaway: INT8 has uniform steps (great when values are evenly spread); FP8 has log-spaced steps,\n"
                "so it tolerates outliers - why FP8 is the default for Hopper/Ada weights, activations and KV-cache.\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
