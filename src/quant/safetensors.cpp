#include "safetensors.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "../core/json.hpp"

namespace vlm {

SafeTensors::SafeTensors(const std::string& path) : path_(path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);  // little-endian on x86/arm
    std::string header(header_len, '\0');
    f.read(&header[0], static_cast<std::streamsize>(header_len));
    data_offset_ = 8 + header_len;
    Json j = JsonParser::parse(header);
    for (const auto& kv : j.o) {
        if (kv.first == "__metadata__") continue;
        TensorInfo t;
        t.dtype = kv.second.at("dtype").s;
        for (const Json& d : kv.second.at("shape").a) t.shape.push_back(d.as_int());
        t.begin = static_cast<uint64_t>(kv.second.at("data_offsets")[0].as_int());
        t.end = static_cast<uint64_t>(kv.second.at("data_offsets")[1].as_int());
        info_[kv.first] = std::move(t);
    }
}

const TensorInfo& SafeTensors::info(const std::string& name) const {
    auto it = info_.find(name);
    if (it == info_.end()) throw std::runtime_error("tensor not found: " + name);
    return it->second;
}

float SafeTensors::half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    float v;
    if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(man | 0x400), static_cast<int>(exp) - 25);
    return sign ? -v : v;
}

float SafeTensors::bf16_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<float> SafeTensors::load_f32(const std::string& name) const {
    const TensorInfo& t = info(name);
    std::ifstream f(path_, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(data_offset_ + t.begin));
    const int64_t n = t.numel();
    std::vector<float> out(static_cast<size_t>(n));
    if (t.dtype == "F32") {
        f.read(reinterpret_cast<char*>(out.data()), n * 4);
    } else if (t.dtype == "F16" || t.dtype == "BF16") {
        std::vector<uint16_t> raw(static_cast<size_t>(n));
        f.read(reinterpret_cast<char*>(raw.data()), n * 2);
        for (int64_t i = 0; i < n; ++i) out[i] = t.dtype == "F16" ? half_to_float(raw[i]) : bf16_to_float(raw[i]);
    } else {
        throw std::runtime_error("unsupported dtype " + t.dtype + " for " + name);
    }
    return out;
}

}  // namespace vlm
