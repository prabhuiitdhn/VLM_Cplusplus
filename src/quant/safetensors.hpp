// Reader for .safetensors checkpoints (header = JSON, data = raw little-endian tensors).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vlm {

struct TensorInfo {
    std::string dtype;  // "F32", "F16", "BF16"
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;  // byte range inside the data section
    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

class SafeTensors {
public:
    explicit SafeTensors(const std::string& path);
    const std::map<std::string, TensorInfo>& tensors() const { return info_; }
    bool has(const std::string& name) const { return info_.count(name) > 0; }
    const TensorInfo& info(const std::string& name) const;
    std::vector<float> load_f32(const std::string& name) const;  // converts F16/BF16 to float

    static float half_to_float(uint16_t h);
    static float bf16_to_float(uint16_t b);

private:
    std::string path_;
    uint64_t data_offset_ = 0;
    std::map<std::string, TensorInfo> info_;
};

}  // namespace vlm
