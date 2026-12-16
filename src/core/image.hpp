// Image loading, PIL-compatible Lanczos resize, and VLM preprocessing (resize -> rescale -> normalize -> CHW).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace vlm {

struct ImageU8 {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;  // interleaved RGB, size w*h*3
};

struct PixelInput {
    int h = 0, w = 0;
    std::vector<float> chw;  // [3, h, w]
};

ImageU8 load_image(const std::string& path);                      // any format stb_image reads, forced to RGB
ImageU8 crop(const ImageU8& img, int x, int y, int w, int h);     // clamps to image bounds
ImageU8 resize_lanczos(const ImageU8& img, int out_w, int out_h); // same filter as PIL Image.LANCZOS
PixelInput preprocess(const ImageU8& img, int size, const float mean[3], const float stddev[3]);
ImageU8 make_test_image(int w = 640, int h = 480);                // synthetic scene so demos run without data
bool save_png(const std::string& path, const ImageU8& img);

}  // namespace vlm
