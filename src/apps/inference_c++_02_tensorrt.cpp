// INFERENCE WAY 2 - TensorRT (C++ API, TensorRT 10.x): build an engine from the ONNX vision encoder (FP32 / FP16 / INT8 with
// calibration), run it, and compare with ONNX Runtime. The decoder stays on ONNX Runtime (a KV-cache decoder in TensorRT is what
// TensorRT-LLM is for - see file 05). T1200 (Turing) supports FP32/FP16/INT8, not FP8.
//
// Build:   build.bat -DTENSORRT_ROOT=C:/TensorRT-10.x -DCUDA_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.x"
//          (put TensorRT\lib and CUDA\bin on PATH at run time)
// Run:     inference_cpp_02_tensorrt --model-dir models/SmolVLM-256M-Instruct --precision fp16
//          inference_cpp_02_tensorrt --precision int8 --calib-dir path/to/typical/images   (INT8 needs representative images!)
//
// NOTE: this file is only compiled when TENSORRT_ROOT and CUDA_ROOT are set. It follows the TensorRT 10 API
// (createNetworkV2(0), enqueueV3, set/getTensorAddress) and could not be compiled on the machine it was written on.
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

#include "../core/args.hpp"
#include "../core/metrics.hpp"
#include "../engine/vlm_pipeline.hpp"

namespace fs = std::filesystem;
using namespace nvinfer1;

#define CUDA_CHECK(x)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (x);                                                                           \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x); \
    } while (0)

namespace {

class Logger : public ILogger {
public:
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[TRT] %s\n", msg);
    }
};
Logger g_logger;

template <class T>
using Ptr = std::unique_ptr<T>;

// Fixed-shape profile: the vision encoder always sees one 512x512 image.
Dims fixed_dims(const char* name, Dims d, int h, int w) {
    std::string n = name;
    if (n == "pixel_values") { d.nbDims = 5; d.d[0] = 1; d.d[1] = 1; d.d[2] = 3; d.d[3] = h; d.d[4] = w; }
    else if (n == "pixel_attention_mask") { d.nbDims = 4; d.d[0] = 1; d.d[1] = 1; d.d[2] = h; d.d[3] = w; }
    return d;
}

// Entropy calibrator: feeds preprocessed images so TensorRT can pick INT8 activation scales.
class ImageCalibrator : public IInt8EntropyCalibrator2 {
public:
    ImageCalibrator(std::vector<vlm::PixelInput> images, const std::string& cache_path)
        : images_(std::move(images)), cache_path_(cache_path) {
        const auto& p = images_.front();
        CUDA_CHECK(cudaMalloc(&d_pix_, p.chw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mask_, static_cast<size_t>(p.h) * p.w));
        std::vector<uint8_t> ones(static_cast<size_t>(p.h) * p.w, 1);
        CUDA_CHECK(cudaMemcpy(d_mask_, ones.data(), ones.size(), cudaMemcpyHostToDevice));
    }
    ~ImageCalibrator() override { cudaFree(d_pix_); cudaFree(d_mask_); }

    int32_t getBatchSize() const noexcept override { return 1; }
    bool getBatch(void* bindings[], const char* names[], int32_t nb) noexcept override {
        if (next_ >= images_.size()) return false;
        const auto& p = images_[next_++];
        if (cudaMemcpy(d_pix_, p.chw.data(), p.chw.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        for (int i = 0; i < nb; ++i) bindings[i] = std::string(names[i]) == "pixel_values" ? d_pix_ : d_mask_;
        return true;
    }
    const void* readCalibrationCache(size_t& length) noexcept override {
        std::ifstream f(cache_path_, std::ios::binary);
        cache_.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        length = cache_.size();
        return cache_.empty() ? nullptr : cache_.data();
    }
    void writeCalibrationCache(const void* data, size_t length) noexcept override {
        std::ofstream(cache_path_, std::ios::binary).write(static_cast<const char*>(data), static_cast<std::streamsize>(length));
    }

private:
    std::vector<vlm::PixelInput> images_;
    std::string cache_path_;
    std::vector<char> cache_;
    size_t next_ = 0;
    void *d_pix_ = nullptr, *d_mask_ = nullptr;
};

std::vector<vlm::PixelInput> load_calibration(const std::string& dir, const vlm::VlmConfig& cfg, int max_images) {
    std::vector<vlm::PixelInput> out;
    if (!dir.empty()) {
        for (const auto& e : fs::directory_iterator(dir)) {
            auto ext = e.path().extension().string();
            if (ext != ".jpg" && ext != ".jpeg" && ext != ".png") continue;
            out.push_back(vlm::preprocess(vlm::load_image(e.path().string()), cfg.image_size, cfg.image_mean, cfg.image_std));
            if (static_cast<int>(out.size()) >= max_images) break;
        }
    }
    if (out.empty()) {
        std::fprintf(stderr, "WARNING: no calibration images (use --calib-dir). Using one synthetic image - INT8 accuracy will be poor.\n");
        out.push_back(vlm::preprocess(vlm::make_test_image(), cfg.image_size, cfg.image_mean, cfg.image_std));
    }
    return out;
}

void build_engine(const fs::path& onnx, const fs::path& engine_path, const std::string& precision, const vlm::VlmConfig& cfg,
                  const std::string& calib_dir) {
    Ptr<IBuilder> builder(createInferBuilder(g_logger));
    Ptr<INetworkDefinition> network(builder->createNetworkV2(0));  // TensorRT 10: always explicit batch
    Ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, g_logger));
    if (!parser->parseFromFile(onnx.string().c_str(), static_cast<int>(ILogger::Severity::kWARNING)))
        throw std::runtime_error("TensorRT ONNX parser failed for " + onnx.string());

    Ptr<IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);
    IOptimizationProfile* profile = builder->createOptimizationProfile();
    for (int i = 0; i < network->getNbInputs(); ++i) {
        ITensor* in = network->getInput(i);
        Dims d = fixed_dims(in->getName(), in->getDimensions(), cfg.image_size, cfg.image_size);
        profile->setDimensions(in->getName(), OptProfileSelector::kMIN, d);
        profile->setDimensions(in->getName(), OptProfileSelector::kOPT, d);
        profile->setDimensions(in->getName(), OptProfileSelector::kMAX, d);
    }
    config->addOptimizationProfile(profile);

    std::unique_ptr<ImageCalibrator> calibrator;
    if (precision == "fp16" || precision == "int8") {
        if (!builder->platformHasFastFp16()) throw std::runtime_error("GPU has no fast FP16");
        config->setFlag(BuilderFlag::kFP16);  // layers that cannot run INT8 fall back to FP16
    }
    if (precision == "int8") {
        if (!builder->platformHasFastInt8()) throw std::runtime_error("GPU has no fast INT8");
        config->setFlag(BuilderFlag::kINT8);
        calibrator = std::make_unique<ImageCalibrator>(load_calibration(calib_dir, cfg, 64), engine_path.string() + ".calib");
        config->setInt8Calibrator(calibrator.get());
    }
    std::printf("building %s engine (this takes a minute)...\n", precision.c_str());
    Ptr<IHostMemory> blob(builder->buildSerializedNetwork(*network, *config));
    if (!blob) throw std::runtime_error("engine build failed");
    fs::create_directories(engine_path.parent_path());
    std::ofstream(engine_path, std::ios::binary).write(static_cast<const char*>(blob->data()), static_cast<std::streamsize>(blob->size()));
    std::printf("saved %s (%.1f MB)\n", engine_path.string().c_str(), blob->size() / 1048576.0);
}

class TrtVisionEncoder : public vlm::IVisionEncoder {
public:
    explicit TrtVisionEncoder(const fs::path& engine_path) {
        std::ifstream f(engine_path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open engine " + engine_path.string());
        std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        runtime_.reset(createInferRuntime(g_logger));
        engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
        if (!engine_) throw std::runtime_error("cannot deserialize engine (built with another TensorRT/GPU?)");
        ctx_.reset(engine_->createExecutionContext());
        CUDA_CHECK(cudaStreamCreate(&stream_));
    }
    ~TrtVisionEncoder() override {
        cudaFree(d_pix_); cudaFree(d_mask_); cudaFree(d_out_);
        cudaStreamDestroy(stream_);
    }

    vlm::ImageFeatures encode(const vlm::PixelInput& px) override {
        const size_t mask_n = static_cast<size_t>(px.h) * px.w;
        if (!d_pix_) {  // allocate on first use, when the image size is known
            CUDA_CHECK(cudaMalloc(&d_pix_, px.chw.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mask_, mask_n));
            std::vector<uint8_t> ones(mask_n, 1);
            CUDA_CHECK(cudaMemcpy(d_mask_, ones.data(), mask_n, cudaMemcpyHostToDevice));
        }
        for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
            const char* n = engine_->getIOTensorName(i);
            if (engine_->getTensorIOMode(n) != TensorIOMode::kINPUT) continue;
            Dims d = fixed_dims(n, engine_->getTensorShape(n), px.h, px.w);
            ctx_->setInputShape(n, d);
            ctx_->setTensorAddress(n, std::string(n) == "pixel_values" ? d_pix_ : d_mask_);
        }
        const char* out_name = nullptr;
        for (int i = 0; i < engine_->getNbIOTensors() && !out_name; ++i)
            if (engine_->getTensorIOMode(engine_->getIOTensorName(i)) == TensorIOMode::kOUTPUT) out_name = engine_->getIOTensorName(i);
        Dims od = ctx_->getTensorShape(out_name);
        size_t n = 1;
        for (int i = 0; i < od.nbDims; ++i) n *= static_cast<size_t>(od.d[i]);
        if (n > out_capacity_) {
            cudaFree(d_out_);
            CUDA_CHECK(cudaMalloc(&d_out_, n * sizeof(float)));
            out_capacity_ = n;
        }
        ctx_->setTensorAddress(out_name, d_out_);

        CUDA_CHECK(cudaMemcpyAsync(d_pix_, px.chw.data(), px.chw.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        if (!ctx_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueueV3 failed");
        vlm::ImageFeatures f;
        f.data.resize(n);
        CUDA_CHECK(cudaMemcpyAsync(f.data.data(), d_out_, n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        f.dim = od.d[od.nbDims - 1];
        f.tokens = static_cast<int64_t>(n) / f.dim;
        return f;
    }
    const char* name() const override { return "tensorrt"; }

private:
    Ptr<IRuntime> runtime_;
    Ptr<ICudaEngine> engine_;
    Ptr<IExecutionContext> ctx_;
    cudaStream_t stream_{};
    void *d_pix_ = nullptr, *d_mask_ = nullptr, *d_out_ = nullptr;
    size_t out_capacity_ = 0;
};

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

}  // namespace

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    const fs::path dir = args.get("model-dir", "models/SmolVLM-256M-Instruct");
    const std::string precision = args.get("precision", "fp16");
    vlm::VlmConfig cfg = vlm::load_vlm_config(dir);

    const fs::path engine = dir / "trt" / ("vision_encoder_" + precision + ".engine");
    if (args.has("rebuild") || !fs::exists(engine))
        build_engine(dir / "onnx" / "vision_encoder.onnx", engine, precision, cfg, args.get("calib-dir"));

    vlm::OrtOptions ort;
    ort.model_dir = dir;
    ort.variant = args.get("variant", "");
    ort.threads = args.geti("threads", 0);
    vlm::ImageU8 image = args.has("image") ? vlm::load_image(args.get("image")) : vlm::make_test_image();

    // 1) encoder-only comparison: latency and numerical agreement with ONNX Runtime FP32
    auto trt = std::make_unique<TrtVisionEncoder>(engine);
    auto ort_enc = vlm::make_ort_vision_encoder(ort);
    auto px = vlm::preprocess(image, cfg.image_size, cfg.image_mean, cfg.image_std);
    auto time_encoder = [&](vlm::IVisionEncoder& e, vlm::ImageFeatures& out) {
        for (int i = 0; i < 5; ++i) out = e.encode(px);  // warm-up
        std::vector<double> ms;
        for (int i = 0; i < 30; ++i) { vlm::Timer t; out = e.encode(px); ms.push_back(t.ms()); }
        return vlm::summarize(ms);
    };
    vlm::ImageFeatures f_trt, f_ort;
    auto s_ort = time_encoder(*ort_enc, f_ort);
    auto s_trt = time_encoder(*trt, f_trt);
    std::printf("\nvision encoder  ORT CPU: median %.2f ms (p95 %.2f)   TensorRT %s: median %.2f ms (p95 %.2f)   speed-up %.1fx\n",
                s_ort.median, s_ort.p95, precision.c_str(), s_trt.median, s_trt.p95, s_ort.median / s_trt.median);
    std::printf("feature cosine similarity TRT vs ORT: %.5f   (fp16 ~0.9999, int8 ~0.99 with good calibration)\n", cosine(f_ort.data, f_trt.data));

    // 2) full VLM: TensorRT vision encoder + ONNX Runtime decoder
    vlm::VlmPipeline pipe(dir, std::move(trt), ort);
    vlm::GenerateOptions gen;
    gen.max_new_tokens = args.geti("max-new", 48);
    pipe.generate(image, args.get("prompt", "Describe this image in one sentence."), gen);  // warm-up
    auto r = pipe.generate(image, args.get("prompt", "Describe this image in one sentence."), gen);
    r.metrics.label = "TensorRT vision (" + precision + ") + ONNX Runtime decoder";
    r.metrics.print();
    std::printf("\nTEXT: %s\n", r.text.c_str());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
