// INFERENCE WAY 6 - INT8 quantization lab (W8A8, per-tensor vs per-channel, SmoothQuant) on a real SmolVLM weight.
// The ready-made INT8 *graph* is run by inference_cpp_01_onnxruntime --variant _int8; this file shows what is inside it.
//
//   inference_cpp_06_quant_int8 [--model-dir models/SmolVLM-256M-Instruct] [--tensor layers.0.self_attn.q_proj.weight]
#include <cmath>
#include <cstdio>

#include "../core/args.hpp"
#include "../quant/int8.hpp"
#include "../quant/weights.hpp"

namespace {
double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - b[i]) * (a[i] - b[i]); den += a[i] * a[i]; }
    return std::sqrt(num / den);
}
std::vector<float> matvec(const std::vector<float>& w, int rows, int cols, const float* x) {
    std::vector<float> y(rows, 0.f);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) y[r] += w[static_cast<size_t>(r) * cols + c] * x[c];
    return y;
}
}  // namespace

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    auto s = vlm::load_weight_sample(args.get("model-dir", "models/SmolVLM-256M-Instruct"),
                                     args.get("tensor", "layers.0.self_attn.q_proj.weight"), 64);
    vlm::print_sample(s);

    auto per_tensor = vlm::quantize_int8(s.w.data(), s.rows, s.cols, false);
    auto per_chan = vlm::quantize_int8(s.w.data(), s.rows, s.cols, true);
    std::printf("\n[weights only] relative error   per-tensor: %.4f%%   per-channel: %.4f%%\n",
                100 * rel_err(s.w, vlm::dequantize(per_tensor)), 100 * rel_err(s.w, vlm::dequantize(per_chan)));
    std::printf("size           fp32: %.2f MB   int8: %.2f MB (+%zu scales)\n", s.w.size() * 4 / 1048576.0,
                s.w.size() / 1048576.0, per_chan.scale.size());

    // W8A8: weights per-channel, activations dynamic per-tensor, int32 accumulate
    auto run_w8a8 = [&](const vlm::QInt8& q, const std::vector<float>& wref, const std::vector<float>& X, int nx, const float* col_div) {
        double e = 0;
        for (int i = 0; i < nx; ++i) {
            std::vector<float> x(X.begin() + static_cast<size_t>(i) * s.cols, X.begin() + static_cast<size_t>(i + 1) * s.cols);
            if (col_div) for (int c = 0; c < s.cols; ++c) x[c] /= col_div[c];
            std::vector<float> y(s.rows);
            vlm::gemv_w8a8(q, vlm::quantize_acts(x.data(), s.cols), y.data());
            e += rel_err(matvec(s.w, s.rows, s.cols, &X[static_cast<size_t>(i) * s.cols]), y);
        }
        (void)wref;
        return e / nx;
    };
    std::printf("[W8A8 output]  mean relative error: %.4f%%\n", 100 * run_w8a8(per_chan, s.w, s.X, 32, nullptr));

    // inject one massive activation channel (what LLM activations look like) and fix it with SmoothQuant
    std::vector<float> Xo = s.X, absmax(s.cols, 0.f);
    for (int i = 0; i < s.n; ++i) Xo[static_cast<size_t>(i) * s.cols + 3] *= 60.f;
    for (int i = 0; i < s.n; ++i)
        for (int c = 0; c < s.cols; ++c) absmax[c] = std::max(absmax[c], std::fabs(Xo[static_cast<size_t>(i) * s.cols + c]));
    double before = run_w8a8(per_chan, s.w, Xo, 32, nullptr);
    auto sc = vlm::smooth_scales(absmax, s.w.data(), s.rows, s.cols, 0.5f);
    std::vector<float> ws(s.w);
    for (int r = 0; r < s.rows; ++r) for (int c = 0; c < s.cols; ++c) ws[static_cast<size_t>(r) * s.cols + c] *= sc[c];
    auto q_smooth = vlm::quantize_int8(ws.data(), s.rows, s.cols, true);
    double after = run_w8a8(q_smooth, s.w, Xo, 32, sc.data());
    std::printf("[outlier channel x60]  W8A8 error plain: %.3f%%   with SmoothQuant(a=0.5): %.3f%%\n", 100 * before, 100 * after);
    std::printf("\nTakeaway: per-channel weight scales fix weight outliers; SmoothQuant moves activation outliers into the weights.\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
