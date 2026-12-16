// INFERENCE WAY 8 - 4-bit weight-only quantization lab: RTN vs AWQ vs GPTQ, packed layouts, W4A16 GEMV.
// vLLM / TensorRT-LLM / llama.cpp load checkpoints produced by exactly these algorithms; this file shows what is inside.
//
//   inference_cpp_08_quant_int4_awq_gptq [--model-dir ...] [--tensor layers.0.self_attn.q_proj.weight] [--group 64] [--calib 128]
#include <cmath>
#include <cstdio>

#include "../core/args.hpp"
#include "../core/metrics.hpp"
#include "../quant/int4.hpp"
#include "../quant/weights.hpp"

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    const int calib = args.geti("calib", 2048), group = args.geti("group", 64), holdout = 128;
    auto s = vlm::load_weight_sample(args.get("model-dir", "models/SmolVLM-256M-Instruct"),
                                     args.get("tensor", "layers.0.self_attn.q_proj.weight"), calib + holdout);
    vlm::print_sample(s);
    if (calib < s.cols * 2)
        std::printf("WARNING: GPTQ needs calibration rows >> input columns (%d vs %d); with fewer it overfits and loses to RTN.\n", calib, s.cols);
    if (s.cols % group != 0) throw std::runtime_error("--group must divide the number of input columns (" + std::to_string(s.cols) + ")");
    const float* Xc = s.X.data();                                   // calibration activations
    const float* Xh = s.X.data() + static_cast<size_t>(calib) * s.cols;  // held-out activations

    vlm::Timer t;
    auto rtn = vlm::quantize_rtn(s.w.data(), s.rows, s.cols, group);
    double t_rtn = t.ms();
    t.reset();
    float alpha = 0;
    auto awq = vlm::quantize_awq(s.w.data(), s.rows, s.cols, group, Xc, calib, &alpha);
    double t_awq = t.ms();
    t.reset();
    auto gptq = vlm::quantize_gptq(s.w.data(), s.rows, s.cols, group, Xc, calib);
    double t_gptq = t.ms();

    auto eval = [&](const vlm::QInt4& q) {
        return vlm::output_error(s.w.data(), vlm::dequantize(q).data(), s.rows, s.cols, Xh, holdout);
    };
    const double base = eval(rtn);
    std::printf("\ngroup=%d, calibration=%d samples, evaluation on %d held-out samples\n", group, calib, holdout);
    std::printf("%-6s %14s %12s %12s\n", "method", "output MSE", "vs RTN", "quant time");
    std::printf("%-6s %14.6f %11.1f%% %9.0f ms\n", "RTN", base, 100.0, t_rtn);
    std::printf("%-6s %14.6f %11.1f%% %9.0f ms   (alpha=%.2f)\n", "AWQ", eval(awq), 100 * eval(awq) / base, t_awq, alpha);
    std::printf("%-6s %14.6f %11.1f%% %9.0f ms\n", "GPTQ", eval(gptq), 100 * eval(gptq) / base, t_gptq);

    const double fp16_mb = s.w.size() * 2 / 1048576.0;
    const double int4_mb = (s.w.size() / 2 + rtn.scale.size() * 2 + rtn.zero.size() / 2) / 1048576.0;
    std::printf("\nsize: fp16 %.3f MB -> int4 %.3f MB (%.1fx smaller, scales+zeros included)\n", fp16_mb, int4_mb, fp16_mb / int4_mb);

    // packed checkpoint layouts
    auto pg = vlm::pack_gptq(gptq);
    auto pa = vlm::pack_awq(awq);
    std::printf("GPTQ pack [cols/8=%d, rows=%d] round-trip: %s\n", s.cols / 8, s.rows, vlm::unpack_gptq(pg, s.rows, s.cols) == gptq.q ? "OK" : "FAIL");
    if (s.rows % 8 == 0)
        std::printf("AWQ  pack [cols=%d, rows/8=%d] round-trip: %s   (order 0,2,4,6,1,3,5,7)\n", s.cols, s.rows / 8,
                    vlm::unpack_awq(pa, s.rows, s.cols) == awq.q ? "OK" : "FAIL");

    // the kernel contract: y = W_hat x with dequantization fused into the dot product
    std::vector<float> y(s.rows), yref(s.rows, 0.f), what = vlm::dequantize(gptq);
    vlm::gemv_w4a16(gptq, Xh, y.data());
    double maxdiff = 0;
    for (int r = 0; r < s.rows; ++r) {
        for (int c = 0; c < s.cols; ++c) yref[r] += what[static_cast<size_t>(r) * s.cols + c] * Xh[c];
        maxdiff = std::max(maxdiff, static_cast<double>(std::fabs(yref[r] - y[r])));
    }
    std::printf("W4A16 GEMV vs dequantize-then-matmul: max abs diff %.2e\n", maxdiff);
    std::printf("\nTakeaway: AWQ protects salient channels with scales (fast, robust); GPTQ compensates rounding error with the\n"
                "inverse Hessian (slower, usually best at 3-4 bits). Both end up as the same W4A16 kernel at inference time.\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
