#include "ort_decoder.hpp"

#include "ort_util.hpp"

namespace vlm {

struct OrtDecoder::Impl {
    Ort::Session embed_session;
    Ort::Session dec_session;
    IoInfo embed_io, dec_io;
    Ort::MemoryInfo mem;
    VlmConfig cfg;

    std::vector<int> past_in_idx;      // decoder input index of every past_key_values.* tensor
    std::vector<int> present_out_idx;  // matching present.* output index
    std::vector<Ort::Value> past;      // owned by ORT, replaced after every Run
    int64_t past_len = 0;
    int out_logits = 0;
    int hidden = 0;

    static std::string present_name(const std::string& past_name) {
        return "present" + past_name.substr(std::string("past_key_values").size());
    }

    Impl(const OrtOptions& opt, const VlmConfig& c)
        : embed_session(ort_env(), resolve_onnx(opt.model_dir / "onnx", "embed_tokens", opt.variant).c_str(),
                        make_session_options(opt.cuda, opt.threads)),
          dec_session(ort_env(), resolve_onnx(opt.model_dir / "onnx", "decoder_model_merged", opt.variant).c_str(),
                      make_session_options(opt.cuda, opt.threads)),
          embed_io(describe(embed_session)),
          dec_io(describe(dec_session)),
          mem(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          cfg(c) {
        for (size_t i = 0; i < dec_io.in_names.size(); ++i) {
            if (dec_io.in_names[i].rfind("past_key_values", 0) != 0) continue;
            if (dec_io.in_types[i] != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                throw std::runtime_error("decoder KV-cache is not fp32 (" + dec_io.in_names[i] +
                                         "); use the fp32/int8/q4 variants");
            int o = dec_io.out_index(present_name(dec_io.in_names[i]));
            if (o < 0) throw std::runtime_error("no present output for " + dec_io.in_names[i]);
            past_in_idx.push_back(static_cast<int>(i));
            present_out_idx.push_back(o);
        }
        if (past_in_idx.empty()) throw std::runtime_error("decoder has no past_key_values inputs");
        out_logits = dec_io.out_index("logits");
        if (out_logits < 0) throw std::runtime_error("decoder has no 'logits' output");
        reset_cache();
    }

    void reset_cache() {
        past.clear();
        past_len = 0;
        static float dummy = 0.f;  // zero-element tensors still need a valid pointer for some ORT builds
        for (int idx : past_in_idx) {
            const auto& sh = dec_io.in_shapes[idx];  // [batch, kv_heads, past_seq, head_dim]
            int64_t heads = sh.size() > 1 && sh[1] > 0 ? sh[1] : cfg.kv_heads;
            int64_t hd = sh.size() > 3 && sh[3] > 0 ? sh[3] : cfg.head_dim;
            std::vector<int64_t> shape = {1, heads, 0, hd};
            past.push_back(Ort::Value::CreateTensor<float>(mem, &dummy, 0, shape.data(), shape.size()));
        }
    }
};

OrtDecoder::OrtDecoder(const OrtOptions& opt, const VlmConfig& cfg) : impl_(std::make_unique<Impl>(opt, cfg)) {
    // hidden size from the embedding graph output [1, T, hidden]
    std::vector<int64_t> probe_ids = {0};
    impl_->hidden = static_cast<int>(embed(probe_ids).size());
}

OrtDecoder::~OrtDecoder() = default;

int OrtDecoder::hidden() const { return impl_->hidden; }
int64_t OrtDecoder::past_len() const { return impl_->past_len; }
void OrtDecoder::reset() { impl_->reset_cache(); }

std::vector<float> OrtDecoder::embed(const std::vector<int64_t>& ids) {
    auto& m = *impl_;
    std::vector<int64_t> shape = {1, static_cast<int64_t>(ids.size())};
    Ort::Value in = Ort::Value::CreateTensor<int64_t>(m.mem, const_cast<int64_t*>(ids.data()), ids.size(), shape.data(), 2);
    const char* in_n = m.embed_io.in_names[0].c_str();
    const char* out_n = m.embed_io.out_names[0].c_str();
    auto out = m.embed_session.Run(Ort::RunOptions{nullptr}, &in_n, &in, 1, &out_n, 1);
    auto info = out[0].GetTensorTypeAndShapeInfo();
    const float* p = out[0].GetTensorData<float>();
    return std::vector<float>(p, p + info.GetElementCount());
}

std::vector<float> OrtDecoder::forward(const float* embeds, int64_t T) {
    auto& m = *impl_;
    std::vector<std::vector<uint8_t>> storage;
    std::vector<Ort::Value> inputs;
    inputs.reserve(m.dec_io.in_names.size());
    std::vector<int64_t> pos_data(T);
    for (int64_t i = 0; i < T; ++i) pos_data[i] = m.past_len + i;

    size_t past_i = 0;
    for (size_t i = 0; i < m.dec_io.in_names.size(); ++i) {
        const std::string& n = m.dec_io.in_names[i];
        if (n == "inputs_embeds") {
            std::vector<int64_t> shape = {1, T, m.hidden};
            inputs.push_back(Ort::Value::CreateTensor<float>(m.mem, const_cast<float*>(embeds),
                                                             static_cast<size_t>(T) * m.hidden, shape.data(), 3));
        } else if (n == "attention_mask") {
            inputs.push_back(make_filled(m.mem, m.dec_io.in_types[i], {1, m.past_len + T}, 1.0, storage));
        } else if (n == "position_ids") {
            std::vector<int64_t> shape = {1, T};
            inputs.push_back(Ort::Value::CreateTensor<int64_t>(m.mem, pos_data.data(), pos_data.size(), shape.data(), 2));
        } else if (n.rfind("past_key_values", 0) == 0) {
            inputs.push_back(std::move(m.past[past_i++]));
        } else {
            throw std::runtime_error("decoder: unexpected input '" + n + "'");
        }
    }

    std::vector<const char*> in_c, out_c;
    for (auto& s : m.dec_io.in_names) in_c.push_back(s.c_str());
    for (auto& s : m.dec_io.out_names) out_c.push_back(s.c_str());
    auto outs = m.dec_session.Run(Ort::RunOptions{nullptr}, in_c.data(), inputs.data(), inputs.size(), out_c.data(), out_c.size());

    // new cache = present.* outputs; the old tensors die with `inputs`
    m.past.clear();
    for (int o : m.present_out_idx) m.past.push_back(std::move(outs[o]));
    m.past_len += T;

    auto linfo = outs[m.out_logits].GetTensorTypeAndShapeInfo();
    auto lshape = linfo.GetShape();  // [1, T, vocab]
    const int64_t vocab = lshape.back();
    const float* logits = outs[m.out_logits].GetTensorData<float>();
    return std::vector<float>(logits + (T - 1) * vocab, logits + T * vocab);
}

std::vector<KvView> OrtDecoder::kv_views() {
    std::vector<KvView> v;
    for (size_t i = 0; i < impl_->past.size(); ++i) {
        auto shape = impl_->past[i].GetTensorTypeAndShapeInfo().GetShape();  // [1, heads, seq, head_dim]
        v.push_back({impl_->dec_io.in_names[impl_->past_in_idx[i]], impl_->past[i].GetTensorMutableData<float>(),
                     shape[1], shape[2], shape[3]});
    }
    return v;
}

size_t OrtDecoder::kv_bytes() const {
    size_t b = 0;
    for (const auto& t : impl_->past) b += t.GetTensorTypeAndShapeInfo().GetElementCount() * sizeof(float);
    return b;
}

}  // namespace vlm
