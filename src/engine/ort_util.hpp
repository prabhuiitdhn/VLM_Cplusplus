// Small helpers around the ONNX Runtime C++ API shared by the vision encoder and the decoder.
#pragma once
#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace vlm {

inline Ort::Env& ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "vlm");
    return env;
}

inline Ort::SessionOptions make_session_options(bool cuda, int threads) {
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (threads > 0) so.SetIntraOpNumThreads(threads);
    if (cuda) {
        OrtCUDAProviderOptions cuda_opts{};
        so.AppendExecutionProvider_CUDA(cuda_opts);  // throws if this ORT build has no CUDA EP
    }
    return so;
}

struct IoInfo {
    std::vector<std::string> in_names, out_names;
    std::vector<ONNXTensorElementDataType> in_types, out_types;
    std::vector<std::vector<int64_t>> in_shapes;  // -1 for dynamic dims

    int in_index(const std::string& n) const {
        for (size_t i = 0; i < in_names.size(); ++i) if (in_names[i] == n) return static_cast<int>(i);
        return -1;
    }
    int out_index(const std::string& n) const {
        for (size_t i = 0; i < out_names.size(); ++i) if (out_names[i] == n) return static_cast<int>(i);
        return -1;
    }
};

inline IoInfo describe(Ort::Session& s) {
    Ort::AllocatorWithDefaultOptions alloc;
    IoInfo io;
    for (size_t i = 0; i < s.GetInputCount(); ++i) {
        io.in_names.emplace_back(s.GetInputNameAllocated(i, alloc).get());
        auto info = s.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        io.in_types.push_back(info.GetElementType());
        io.in_shapes.push_back(info.GetShape());
    }
    for (size_t i = 0; i < s.GetOutputCount(); ++i) {
        io.out_names.emplace_back(s.GetOutputNameAllocated(i, alloc).get());
        io.out_types.push_back(s.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType());
    }
    return io;
}

inline size_t elem_size(ONNXTensorElementDataType t) {
    switch (t) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return 2;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return 8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return 1;
        default: throw std::runtime_error("unsupported ONNX element type " + std::to_string(static_cast<int>(t)));
    }
}

// Tensor of the type the graph asks for, filled with a constant (attention masks etc.).
// `storage` owns the bytes and must outlive the Run() call.
inline Ort::Value make_filled(const Ort::MemoryInfo& mem, ONNXTensorElementDataType t, const std::vector<int64_t>& shape,
                              double value, std::vector<std::vector<uint8_t>>& storage) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    storage.emplace_back(static_cast<size_t>(n) * elem_size(t));
    uint8_t* p = storage.back().data();
    for (int64_t i = 0; i < n; ++i) {
        switch (t) {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: reinterpret_cast<float*>(p)[i] = static_cast<float>(value); break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: reinterpret_cast<int64_t*>(p)[i] = static_cast<int64_t>(value); break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: reinterpret_cast<int32_t*>(p)[i] = static_cast<int32_t>(value); break;
            default: p[i] = static_cast<uint8_t>(value); break;  // bool / uint8 / int8
        }
    }
    return Ort::Value::CreateTensor(mem, p, storage.back().size(), shape.data(), shape.size(), t);
}

// Pick "<name><variant>.onnx" and fall back to the fp32 file if that variant was not downloaded.
inline std::filesystem::path resolve_onnx(const std::filesystem::path& dir, const std::string& name, const std::string& variant) {
    auto pick = [&]() {
        auto p = dir / (name + variant + ".onnx");
        if (std::filesystem::exists(p)) return p;
        auto base = dir / (name + ".onnx");
        if (!std::filesystem::exists(base))
            throw std::runtime_error("missing model file: " + base.string() +
                                     "  (run from the repo folder, or pass --model-dir <folder containing onnx/>)");
        return base;
    };
    auto p = pick();
    if (std::filesystem::file_size(p) < 4096)  // a Git LFS pointer file instead of the real model
        throw std::runtime_error(p.string() + " is only " + std::to_string(std::filesystem::file_size(p)) +
                                 " bytes: the model was not downloaded. Run:  git lfs install  then  git lfs pull");
    return p;
}

}  // namespace vlm
