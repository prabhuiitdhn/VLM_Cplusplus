// Vision-encoder interface: ORT and TensorRT implement it, the pipeline does not care which one runs.
#pragma once
#include <cstdint>
#include <vector>

#include "../core/image.hpp"

namespace vlm {

struct ImageFeatures {
    std::vector<float> data;  // [tokens, dim] row-major
    int64_t tokens = 0;
    int64_t dim = 0;
};

class IVisionEncoder {
public:
    virtual ~IVisionEncoder() = default;
    virtual ImageFeatures encode(const PixelInput& pixels) = 0;
    virtual const char* name() const = 0;
};

}  // namespace vlm
