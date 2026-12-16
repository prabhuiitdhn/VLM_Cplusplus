#include "image.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace vlm {
namespace {

double sinc(double x) {
    if (x == 0.0) return 1.0;
    x *= 3.14159265358979323846;
    return std::sin(x) / x;
}

double lanczos3(double x) { return (x > -3.0 && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; }

struct Taps {
    std::vector<int> first;
    std::vector<int> count;
    std::vector<float> weights;  // count[i] weights per output pixel, stored back to back
    int max_count = 0;
};

// Mirrors PIL's ImagingResample coefficient computation (support grows when downscaling = antialiasing).
Taps make_taps(int in_size, int out_size) {
    Taps t;
    const double scale = static_cast<double>(in_size) / out_size;
    const double fscale = std::max(scale, 1.0);
    const double support = 3.0 * fscale;
    t.max_count = static_cast<int>(std::ceil(support)) * 2 + 1;
    for (int o = 0; o < out_size; ++o) {
        const double center = (o + 0.5) * scale;
        int xmin = std::max(0, static_cast<int>(center - support + 0.5));
        int xmax = std::min(in_size, static_cast<int>(center + support + 0.5));
        std::vector<double> w(xmax - xmin);
        double sum = 0;
        for (int x = xmin; x < xmax; ++x) {
            w[x - xmin] = lanczos3((x - center + 0.5) / fscale);
            sum += w[x - xmin];
        }
        t.first.push_back(xmin);
        t.count.push_back(xmax - xmin);
        for (double v : w) t.weights.push_back(static_cast<float>(sum != 0 ? v / sum : v));
    }
    return t;
}

inline uint8_t to_u8(float v) { return static_cast<uint8_t>(std::min(255.f, std::max(0.f, std::floor(v + 0.5f)))); }

}  // namespace

ImageU8 load_image(const std::string& path) {
    int w, h, c;
    stbi_uc* px = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!px) throw std::runtime_error("cannot read image '" + path + "': " + stbi_failure_reason());
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.rgb.assign(px, px + static_cast<size_t>(w) * h * 3);
    stbi_image_free(px);
    return img;
}

ImageU8 crop(const ImageU8& img, int x, int y, int w, int h) {
    x = std::max(0, std::min(x, img.w - 1));
    y = std::max(0, std::min(y, img.h - 1));
    w = std::max(1, std::min(w, img.w - x));
    h = std::max(1, std::min(h, img.h - y));
    ImageU8 out;
    out.w = w;
    out.h = h;
    out.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (int r = 0; r < h; ++r)
        std::copy_n(&img.rgb[((static_cast<size_t>(y) + r) * img.w + x) * 3], static_cast<size_t>(w) * 3,
                    &out.rgb[static_cast<size_t>(r) * w * 3]);
    return out;
}

ImageU8 resize_lanczos(const ImageU8& img, int out_w, int out_h) {
    if (img.w == out_w && img.h == out_h) return img;
    // PIL does the horizontal pass first and rounds to uint8 between the two passes
    Taps tx = make_taps(img.w, out_w);
    std::vector<uint8_t> tmp(static_cast<size_t>(out_w) * img.h * 3);
    for (int y = 0; y < img.h; ++y) {
        const uint8_t* row = &img.rgb[static_cast<size_t>(y) * img.w * 3];
        size_t wi = 0;
        for (int x = 0; x < out_w; ++x) {
            float acc[3] = {0, 0, 0};
            for (int k = 0; k < tx.count[x]; ++k, ++wi)
                for (int c = 0; c < 3; ++c) acc[c] += tx.weights[wi] * row[(tx.first[x] + k) * 3 + c];
            for (int c = 0; c < 3; ++c) tmp[(static_cast<size_t>(y) * out_w + x) * 3 + c] = to_u8(acc[c]);
        }
    }
    Taps ty = make_taps(img.h, out_h);
    ImageU8 out;
    out.w = out_w;
    out.h = out_h;
    out.rgb.resize(static_cast<size_t>(out_w) * out_h * 3);
    size_t wi = 0;
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            float acc[3] = {0, 0, 0};
            for (int k = 0; k < ty.count[y]; ++k)
                for (int c = 0; c < 3; ++c)
                    acc[c] += ty.weights[wi + k] * tmp[(static_cast<size_t>(ty.first[y] + k) * out_w + x) * 3 + c];
            for (int c = 0; c < 3; ++c) out.rgb[(static_cast<size_t>(y) * out_w + x) * 3 + c] = to_u8(acc[c]);
        }
        wi += ty.count[y];
    }
    return out;
}

PixelInput preprocess(const ImageU8& img, int size, const float mean[3], const float stddev[3]) {
    ImageU8 r = resize_lanczos(img, size, size);
    PixelInput p;
    p.h = p.w = size;
    p.chw.resize(static_cast<size_t>(3) * size * size);
    const size_t plane = static_cast<size_t>(size) * size;
    for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c) p.chw[c * plane + i] = (r.rgb[i * 3 + c] / 255.0f - mean[c]) / stddev[c];
    return p;
}

bool save_png(const std::string& path, const ImageU8& img) {
    return stbi_write_png(path.c_str(), img.w, img.h, 3, img.rgb.data(), img.w * 3) != 0;
}

ImageU8 make_test_image(int w, int h) {
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &img.rgb[(static_cast<size_t>(y) * w + x) * 3];
            p[0] = 135; p[1] = 190; p[2] = 235;                                   // sky
            if (y > h * 0.69) { p[0] = 70; p[1] = 140; p[2] = 70; }               // grass
            if (x > w * 0.34 && x < w * 0.66 && y > h * 0.42 && y < h * 0.69) { p[0] = 200; p[1] = 40; p[2] = 40; }  // house
            const int dx = x - static_cast<int>(w * 0.84), dy = y - static_cast<int>(h * 0.17);
            if (dx * dx + dy * dy < (h / 12) * (h / 12)) { p[0] = 250; p[1] = 220; p[2] = 40; }  // sun
        }
    return img;
}

}  // namespace vlm
