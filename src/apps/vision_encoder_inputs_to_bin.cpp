// Converts pictures into the raw binary inputs of vision_encoder.onnx with the SAME preprocessing the pipeline uses
// (Lanczos resize -> x/255 -> (x - mean) / std -> planar CHW), e.g. as calibration / test input for other toolchains.
//
//   vision_encoder_inputs_to_bin [--input-dir input_images] [--out-dir input_bin_images_amba/vision_encoder_bin] [--model-dir models/SmolVLM-256M-Instruct]
//                     [--size 512]      (default: image size, mean and std come from the model's preprocessor_config.json)
//
// Output per picture <name>.<ext>, in <out-dir>/<name>/ (raw little-endian, no header). Each input is a FOLDER named after the ONNX
// input that holds the sample as 0.bin:
//   pixel_values/0.bin           float32 [1, 1, 3, size, size]  (C, H, W), RGB
//   pixel_attention_mask/0.bin   BOOL (1 byte, 1 = valid) [1, 1, size, size], all ones
// Also writes <out-dir>/manifest.txt describing the format.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../core/args.hpp"
#include "../core/config.hpp"
#include "../core/image.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    const fs::path in_dir = args.get("input-dir", "input_images");
    const fs::path out_dir = args.get("out-dir", "input_bin_images_amba/vision_encoder_bin");
    vlm::VlmConfig cfg = vlm::load_vlm_config(args.get("model-dir", "models/SmolVLM-256M-Instruct"));
    const int size = args.geti("size", cfg.image_size);

    if (!fs::is_directory(in_dir)) throw std::runtime_error("input folder not found: " + in_dir.string());
    fs::create_directories(out_dir);

    std::ofstream manifest(out_dir / "manifest.txt");
    manifest << "model: onnx/vision_encoder.onnx   (output: image_features float32 [1, 64, 576])\n"
             << "files per picture: <picture>/pixel_values/0.bin and <picture>/pixel_attention_mask/0.bin (raw little-endian, no header)\n\n"
             << "pixel_values        float32 [1, 1, 3, " << size << ", " << size << "]  = " << sizeof(float) * 3 * size * size << " bytes, layout CHW, channel order RGB\n"
             << "pixel_attention_mask BOOL    [1, 1, " << size << ", " << size << "]  = " << size * size << " bytes, 1 = valid pixel, all 1 (no padding)\n"
             << "preprocessing: Lanczos resize to " << size << "x" << size << ", x/255, (x - mean) / std\n"
             << "mean: " << cfg.image_mean[0] << " " << cfg.image_mean[1] << " " << cfg.image_mean[2] << "\n"
             << "std : " << cfg.image_std[0] << " " << cfg.image_std[1] << " " << cfg.image_std[2] << "\n\n"
             << "pictures:\n";

    int n = 0;
    for (const auto& e : fs::directory_iterator(in_dir)) {
        std::string ext = e.path().extension().string();
        for (auto& c : ext) c = static_cast<char>(::tolower(static_cast<unsigned char>(c)));
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp") continue;

        vlm::ImageU8 img = vlm::load_image(e.path().string());
        vlm::PixelInput px = vlm::preprocess(img, size, cfg.image_mean, cfg.image_std);
        const fs::path pic_dir = out_dir / e.path().stem();
        const fs::path dst = pic_dir / "pixel_values" / "0.bin";
        fs::create_directories(dst.parent_path());
        std::ofstream f(dst, std::ios::binary);
        f.write(reinterpret_cast<const char*>(px.chw.data()), static_cast<std::streamsize>(px.chw.size() * sizeof(float)));
        if (!f) throw std::runtime_error("cannot write " + dst.string());

        // pixel_attention_mask: BOOL (1 byte per element, 1 = valid pixel), all ones because the picture is resized to fill the
        // whole size x size input (no padding) - exactly what OrtVisionEncoder::encode feeds the model.
        const fs::path mdst = pic_dir / "pixel_attention_mask" / "0.bin";
        fs::create_directories(mdst.parent_path());
        const std::vector<uint8_t> mask(static_cast<size_t>(size) * size, 1);
        std::ofstream mf(mdst, std::ios::binary);
        mf.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(mask.size()));
        if (!mf) throw std::runtime_error("cannot write " + mdst.string());

        float mn = px.chw[0], mx = px.chw[0];
        for (float v : px.chw) { mn = std::min(mn, v); mx = std::max(mx, v); }
        std::printf("%-14s %4dx%-4d -> %s/pixel_values/0.bin  [1,1,3,%d,%d] float32, value range [%.3f, %.3f]\n", e.path().filename().string().c_str(), img.w, img.h,
                    e.path().stem().string().c_str(), size, size, mn, mx);
        manifest << e.path().filename().string() << " -> " << e.path().stem().string() << "/  (source " << img.w << "x" << img.h << ", value range [" << mn << ", " << mx << "])\n";
        ++n;
    }
    std::printf("%d file(s) written to %s\n", n, out_dir.string().c_str());
    return n > 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
