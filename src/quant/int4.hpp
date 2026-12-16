// 4-bit weight-only quantization (W4A16): RTN baseline, AWQ-style activation-aware scaling, GPTQ error compensation,
// plus the packed checkpoint layouts used by AutoGPTQ / AutoAWQ and a reference W4 GEMV.
//
// Weight convention: W is [rows = out_features, cols = in_features], y = W x. Groups run along cols.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vlm {

struct QInt4 {
    int rows = 0, cols = 0, group = 128;
    std::vector<uint8_t> q;         // one 0..15 value per byte (unpacked, easy to inspect)
    std::vector<float> scale;       // [rows, cols/group]
    std::vector<uint8_t> zero;      // [rows, cols/group], 0..15
    std::vector<float> in_scale;    // AWQ per-input-channel scale folded into the weights (empty = none)
    int groups() const { return cols / group; }
};

namespace detail {

inline void group_params(const double* v, int n, float& scale, uint8_t& zero) {
    double mn = v[0], mx = v[0];
    for (int i = 1; i < n; ++i) { mn = std::min(mn, v[i]); mx = std::max(mx, v[i]); }
    mn = std::min(mn, 0.0);
    mx = std::max(mx, 0.0);  // keep 0 representable
    double s = (mx - mn) / 15.0;
    if (s < 1e-10) s = 1e-10;
    scale = static_cast<float>(s);
    zero = static_cast<uint8_t>(std::max(0.0, std::min(15.0, std::nearbyint(-mn / s))));
}

inline uint8_t quant1(double v, float scale, uint8_t zero) {
    return static_cast<uint8_t>(std::max(0.0, std::min(15.0, std::nearbyint(v / scale) + zero)));
}

inline double dequant1(uint8_t q, float scale, uint8_t zero) { return (static_cast<int>(q) - static_cast<int>(zero)) * static_cast<double>(scale); }

}  // namespace detail

// Plain round-to-nearest per group. `col_scale` (optional) multiplies the weight columns first (AWQ).
inline QInt4 quantize_rtn(const float* w, int rows, int cols, int group, const float* col_scale = nullptr) {
    if (cols % group != 0) throw std::runtime_error("cols must be a multiple of the group size");
    QInt4 t;
    t.rows = rows; t.cols = cols; t.group = group;
    t.q.resize(static_cast<size_t>(rows) * cols);
    t.scale.resize(static_cast<size_t>(rows) * t.groups());
    t.zero.resize(t.scale.size());
    if (col_scale) t.in_scale.assign(col_scale, col_scale + cols);
    std::vector<double> v(group);
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < t.groups(); ++g) {
            for (int i = 0; i < group; ++i) {
                int c = g * group + i;
                v[i] = static_cast<double>(w[static_cast<size_t>(r) * cols + c]) * (col_scale ? col_scale[c] : 1.f);
            }
            size_t gi = static_cast<size_t>(r) * t.groups() + g;
            detail::group_params(v.data(), group, t.scale[gi], t.zero[gi]);
            for (int i = 0; i < group; ++i) t.q[static_cast<size_t>(r) * cols + g * group + i] = detail::quant1(v[i], t.scale[gi], t.zero[gi]);
        }
    return t;
}

inline std::vector<float> dequantize(const QInt4& t) {
    std::vector<float> w(static_cast<size_t>(t.rows) * t.cols);
    for (int r = 0; r < t.rows; ++r)
        for (int c = 0; c < t.cols; ++c) {
            size_t gi = static_cast<size_t>(r) * t.groups() + c / t.group;
            double v = detail::dequant1(t.q[static_cast<size_t>(r) * t.cols + c], t.scale[gi], t.zero[gi]);
            if (!t.in_scale.empty()) v /= t.in_scale[c];
            w[static_cast<size_t>(r) * t.cols + c] = static_cast<float>(v);
        }
    return w;
}

// mean over samples of ||(W - W_hat) x||^2 ; X is [n, cols]
inline double output_error(const float* w, const float* w_hat, int rows, int cols, const float* X, int n) {
    double total = 0;
    for (int i = 0; i < n; ++i) {
        const float* x = X + static_cast<size_t>(i) * cols;
        for (int r = 0; r < rows; ++r) {
            double d = 0;
            for (int c = 0; c < cols; ++c) d += (static_cast<double>(w[static_cast<size_t>(r) * cols + c]) - w_hat[static_cast<size_t>(r) * cols + c]) * x[c];
            total += d * d;
        }
    }
    return total / n;
}

// AWQ idea: protect the weight columns that see large activations by scaling them up before rounding
// (s_c = mean|x_c|^alpha), then fold 1/s_c back at runtime. alpha is chosen by grid search on calibration data.
inline QInt4 quantize_awq(const float* w, int rows, int cols, int group, const float* X, int n, float* best_alpha = nullptr, int grid = 20) {
    std::vector<double> xmean(cols, 0.0);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < cols; ++c) xmean[c] += std::fabs(X[static_cast<size_t>(i) * cols + c]) / n;
    const int n_eval = std::min(n, 64);
    double best_err = INFINITY;
    QInt4 best;
    std::vector<float> s(cols);
    for (int k = 0; k <= grid; ++k) {
        const double alpha = static_cast<double>(k) / grid;
        double smax = 0, smin = INFINITY;
        for (int c = 0; c < cols; ++c) {
            s[c] = static_cast<float>(std::pow(std::max(xmean[c], 1e-4), alpha));
            smax = std::max<double>(smax, s[c]);
            smin = std::min<double>(smin, s[c]);
        }
        const float norm = static_cast<float>(std::sqrt(smax * smin));
        for (int c = 0; c < cols; ++c) s[c] /= norm;
        QInt4 cand = quantize_rtn(w, rows, cols, group, s.data());
        double err = output_error(w, dequantize(cand).data(), rows, cols, X, n_eval);
        if (err < best_err) { best_err = err; best = std::move(cand); if (best_alpha) *best_alpha = static_cast<float>(alpha); }
    }
    return best;
}

namespace detail {

// A = L L^T (lower), in place on a row-major n x n matrix. Returns false if not positive definite.
inline bool cholesky_lower(std::vector<double>& A, int n) {
    for (int j = 0; j < n; ++j) {
        double d = A[static_cast<size_t>(j) * n + j];
        for (int k = 0; k < j; ++k) d -= A[static_cast<size_t>(j) * n + k] * A[static_cast<size_t>(j) * n + k];
        if (d <= 0) return false;
        d = std::sqrt(d);
        A[static_cast<size_t>(j) * n + j] = d;
        for (int i = j + 1; i < n; ++i) {
            double s = A[static_cast<size_t>(i) * n + j];
            for (int k = 0; k < j; ++k) s -= A[static_cast<size_t>(i) * n + k] * A[static_cast<size_t>(j) * n + k];
            A[static_cast<size_t>(i) * n + j] = s / d;
        }
        for (int i = 0; i < j; ++i) A[static_cast<size_t>(i) * n + j] = 0;
    }
    return true;
}

// Inverse of a lower-triangular matrix.
inline std::vector<double> invert_lower(const std::vector<double>& L, int n) {
    std::vector<double> X(static_cast<size_t>(n) * n, 0.0);
    for (int c = 0; c < n; ++c) {
        X[static_cast<size_t>(c) * n + c] = 1.0 / L[static_cast<size_t>(c) * n + c];
        for (int i = c + 1; i < n; ++i) {
            double s = 0;
            for (int k = c; k < i; ++k) s += L[static_cast<size_t>(i) * n + k] * X[static_cast<size_t>(k) * n + c];
            X[static_cast<size_t>(i) * n + c] = -s / L[static_cast<size_t>(i) * n + i];
        }
    }
    return X;
}

}  // namespace detail

// GPTQ: quantize columns one at a time and push each column's rounding error onto the not-yet-quantized columns,
// weighted by the inverse Hessian H = 2/n X^T X of the layer's inputs.
inline QInt4 quantize_gptq(const float* w, int rows, int cols, int group, const float* X, int n, double damp = 0.01) {
    if (cols % group != 0) throw std::runtime_error("cols must be a multiple of the group size");
    std::vector<double> H(static_cast<size_t>(cols) * cols, 0.0);
    for (int i = 0; i < n; ++i) {
        const float* x = X + static_cast<size_t>(i) * cols;
        for (int a = 0; a < cols; ++a) {
            const double xa = x[a];
            if (xa == 0.0) continue;
            double* Ha = &H[static_cast<size_t>(a) * cols];
            for (int b = 0; b <= a; ++b) Ha[b] += 2.0 / n * xa * x[b];
        }
    }
    for (int a = 0; a < cols; ++a)
        for (int b = a + 1; b < cols; ++b) H[static_cast<size_t>(a) * cols + b] = H[static_cast<size_t>(b) * cols + a];

    std::vector<double> W(w, w + static_cast<size_t>(rows) * cols);
    double mean_diag = 0;
    for (int a = 0; a < cols; ++a) mean_diag += H[static_cast<size_t>(a) * cols + a] / cols;
    for (int a = 0; a < cols; ++a) {
        double& d = H[static_cast<size_t>(a) * cols + a];
        if (d == 0.0) { d = 1.0; for (int r = 0; r < rows; ++r) W[static_cast<size_t>(r) * cols + a] = 0.0; }  // dead input
        d += damp * mean_diag;
    }
    if (!detail::cholesky_lower(H, cols)) throw std::runtime_error("GPTQ: Hessian not positive definite (raise damp)");
    std::vector<double> Linv = detail::invert_lower(H, cols);
    // Hinv = Linv^T Linv ; then U = chol(Hinv)^T (upper) as in the reference implementation
    std::vector<double> Hinv(static_cast<size_t>(cols) * cols, 0.0);
    for (int i = 0; i < cols; ++i)
        for (int k = i; k < cols; ++k) {
            double s = 0;
            for (int m = k; m < cols; ++m) s += Linv[static_cast<size_t>(m) * cols + i] * Linv[static_cast<size_t>(m) * cols + k];
            Hinv[static_cast<size_t>(i) * cols + k] = s;
            Hinv[static_cast<size_t>(k) * cols + i] = s;
        }
    if (!detail::cholesky_lower(Hinv, cols)) throw std::runtime_error("GPTQ: inverse Hessian not positive definite");
    auto U = [&](int i, int j) { return Hinv[static_cast<size_t>(j) * cols + i]; };  // U = L^T

    QInt4 t;
    t.rows = rows; t.cols = cols; t.group = group;
    t.q.resize(static_cast<size_t>(rows) * cols);
    t.scale.resize(static_cast<size_t>(rows) * t.groups());
    t.zero.resize(t.scale.size());
    std::vector<double> col(group);
    for (int i = 0; i < cols; ++i) {
        if (i % group == 0) {  // group parameters come from the already-updated weights
            const int g = i / group;
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < group; ++k) col[k] = W[static_cast<size_t>(r) * cols + i + k];
                size_t gi = static_cast<size_t>(r) * t.groups() + g;
                detail::group_params(col.data(), group, t.scale[gi], t.zero[gi]);
            }
        }
        const double d = U(i, i);
        for (int r = 0; r < rows; ++r) {
            size_t gi = static_cast<size_t>(r) * t.groups() + i / group;
            double& wv = W[static_cast<size_t>(r) * cols + i];
            uint8_t qv = detail::quant1(wv, t.scale[gi], t.zero[gi]);
            t.q[static_cast<size_t>(r) * cols + i] = qv;
            const double err = (wv - detail::dequant1(qv, t.scale[gi], t.zero[gi])) / d;
            double* wr = &W[static_cast<size_t>(r) * cols];
            for (int j = i + 1; j < cols; ++j) wr[j] -= err * U(i, j);
        }
    }
    return t;
}

// y = W_hat x with on-the-fly dequantization: the "W4A16" kernel contract of every 4-bit inference engine.
inline void gemv_w4a16(const QInt4& t, const float* x, float* y) {
    for (int r = 0; r < t.rows; ++r) {
        double acc = 0;
        for (int g = 0; g < t.groups(); ++g) {
            const size_t gi = static_cast<size_t>(r) * t.groups() + g;
            double part = 0;
            for (int i = 0; i < t.group; ++i) {
                const int c = g * t.group + i;
                const double xc = t.in_scale.empty() ? x[c] : x[c] / t.in_scale[c];
                part += (static_cast<int>(t.q[static_cast<size_t>(r) * t.cols + c]) - t.zero[gi]) * xc;
            }
            acc += part * t.scale[gi];
        }
        y[r] = static_cast<float>(acc);
    }
}

// ---- packed layouts (what is actually stored in GPTQ / AWQ checkpoints) -------------------------------
// GPTQ (AutoGPTQ): qweight [cols/8, rows] int32, 8 consecutive INPUT channels per int32, low nibble first.
inline std::vector<uint32_t> pack_gptq(const QInt4& t) {
    std::vector<uint32_t> p(static_cast<size_t>(t.cols / 8) * t.rows, 0);
    for (int r = 0; r < t.rows; ++r)
        for (int c = 0; c < t.cols; ++c)
            p[static_cast<size_t>(c / 8) * t.rows + r] |= static_cast<uint32_t>(t.q[static_cast<size_t>(r) * t.cols + c] & 0xF) << (4 * (c % 8));
    return p;
}
inline std::vector<uint8_t> unpack_gptq(const std::vector<uint32_t>& p, int rows, int cols) {
    std::vector<uint8_t> q(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) q[static_cast<size_t>(r) * cols + c] = (p[static_cast<size_t>(c / 8) * rows + r] >> (4 * (c % 8))) & 0xF;
    return q;
}

// AWQ (AutoAWQ GEMM): qweight [cols, rows/8] int32, 8 consecutive OUTPUT channels per int32 in the
// interleaved order 0,2,4,6,1,3,5,7 (matches the dequant kernel's lop3 tricks).
inline const int* awq_order() { static const int o[8] = {0, 2, 4, 6, 1, 3, 5, 7}; return o; }
inline std::vector<uint32_t> pack_awq(const QInt4& t) {
    std::vector<uint32_t> p(static_cast<size_t>(t.cols) * (t.rows / 8), 0);
    for (int c = 0; c < t.cols; ++c)
        for (int pc = 0; pc < t.rows / 8; ++pc)
            for (int i = 0; i < 8; ++i)
                p[static_cast<size_t>(c) * (t.rows / 8) + pc] |= static_cast<uint32_t>(t.q[static_cast<size_t>(pc * 8 + awq_order()[i]) * t.cols + c] & 0xF) << (4 * i);
    return p;
}
inline std::vector<uint8_t> unpack_awq(const std::vector<uint32_t>& p, int rows, int cols) {
    std::vector<uint8_t> q(static_cast<size_t>(rows) * cols);
    for (int c = 0; c < cols; ++c)
        for (int pc = 0; pc < rows / 8; ++pc)
            for (int i = 0; i < 8; ++i)
                q[static_cast<size_t>(pc * 8 + awq_order()[i]) * cols + c] = (p[static_cast<size_t>(c) * (rows / 8) + pc] >> (4 * i)) & 0xF;
    return q;
}

}  // namespace vlm
