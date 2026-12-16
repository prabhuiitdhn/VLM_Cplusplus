#pragma once
#include <filesystem>
#include <memory>
#include <string>

#include "vision_encoder.hpp"

namespace vlm {

struct OrtOptions {
    std::filesystem::path model_dir;  // folder that contains onnx/
    std::string variant;              // "" (fp32), "_int8", "_q4", ... (fp32 I/O variants only)
    bool cuda = false;
    int threads = 0;
};

std::unique_ptr<IVisionEncoder> make_ort_vision_encoder(const OrtOptions& opt);

}  // namespace vlm
