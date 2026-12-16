#include "ort_vision_encoder.hpp"

#include "ort_util.hpp"

namespace vlm {
namespace {

class OrtVisionEncoder : public IVisionEncoder {
public:
    explicit OrtVisionEncoder(const OrtOptions& opt)
        : session_(ort_env(), resolve_onnx(opt.model_dir / "onnx", "vision_encoder", opt.variant).c_str(),
                   make_session_options(opt.cuda, opt.threads)),
          io_(describe(session_)),
          mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        if (io_.in_types[io_.in_index("pixel_values")] != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("vision encoder expects fp16 input; use the fp32/int8/q4 variants");
    }

    ImageFeatures encode(const PixelInput& px) override {
        std::vector<std::vector<uint8_t>> storage;  // keeps mask buffers alive during Run
        std::vector<Ort::Value> inputs;
        for (size_t i = 0; i < io_.in_names.size(); ++i) {
            const std::string& n = io_.in_names[i];
            const size_t rank = io_.in_shapes[i].size();
            if (n == "pixel_values") {
                // [batch, num_images, 3, H, W] for the SmolVLM export, [batch, 3, H, W] for plain encoders
                std::vector<int64_t> shape = rank == 5 ? std::vector<int64_t>{1, 1, 3, px.h, px.w}
                                                       : std::vector<int64_t>{1, 3, px.h, px.w};
                inputs.push_back(Ort::Value::CreateTensor<float>(mem_, const_cast<float*>(px.chw.data()), px.chw.size(),
                                                                 shape.data(), shape.size()));
            } else if (n == "pixel_attention_mask") {
                std::vector<int64_t> shape = rank == 4 ? std::vector<int64_t>{1, 1, px.h, px.w}
                                                       : std::vector<int64_t>{1, px.h, px.w};
                inputs.push_back(make_filled(mem_, io_.in_types[i], shape, 1.0, storage));
            } else {
                throw std::runtime_error("vision encoder: unexpected input '" + n + "'");
            }
        }
        std::vector<const char*> in_c, out_c;
        for (auto& s : io_.in_names) in_c.push_back(s.c_str());
        out_c.push_back(io_.out_names[0].c_str());

        auto out = session_.Run(Ort::RunOptions{nullptr}, in_c.data(), inputs.data(), inputs.size(), out_c.data(), 1);
        auto info = out[0].GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        ImageFeatures f;
        f.dim = shape.back();
        f.tokens = static_cast<int64_t>(info.GetElementCount()) / f.dim;
        const float* p = out[0].GetTensorData<float>();
        f.data.assign(p, p + info.GetElementCount());
        return f;
    }

    const char* name() const override { return "onnxruntime"; }

private:
    Ort::Session session_;
    IoInfo io_;
    Ort::MemoryInfo mem_;
};

}  // namespace

std::unique_ptr<IVisionEncoder> make_ort_vision_encoder(const OrtOptions& opt) {
    return std::make_unique<OrtVisionEncoder>(opt);
}

}  // namespace vlm
