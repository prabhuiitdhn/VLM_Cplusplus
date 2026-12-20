// Dumps the EXACT inputs of decoder_model_merged.onnx as raw binary files (test / calibration data for other toolchains).
// It runs the real pipeline front half: preprocess -> vision_encoder.onnx -> embed_tokens.onnx -> merge, then (for the decode
// step) one real prefill so the KV-cache holds real values.
//
//   decoder_model_merged_inputs_to_bin [--input-dir input_images] [--out-dir input_bin_images_amba/decoder_model_bin]
//                         [--prompt "Describe this image in one sentence."] [--model-dir models/SmolVLM-256M-Instruct]
//                         [--variant ""|_uint8|_q4]
//
// Per picture <name> two folders are written, every file is raw little-endian, no header. Each input tensor is a FOLDER named after the
// ONNX input (without extension) that holds the sample as 0.bin. The integer tensors are stored once per dtype in their own
// sub-folder (int64/ = the model's declared type, int8/ = same values in 1 byte), with identical names:
//   <name>/prefill/        (T = prompt length, past = 0)
//       inputs_embeds/0.bin            float32 [1, T, hidden]   image features already merged in
//       int64/attention_mask/0.bin     int64   [1, T]           all ones
//       int64/position_ids/0.bin       int64   [1, T]           0 .. T-1
//       int8/attention_mask/0.bin      int8    [1, T]           same values (0/1), 1 byte each
//       int8/position_ids/0.bin        int8    [1, T]           same values (only valid while positions <= 127)
//       past_key_values.<L>.key/0.bin    float32 [1, kv_heads, 0, head_dim]   EMPTY files (0 bytes), L = 0 .. layers-1
//       past_key_values.<L>.value/0.bin  same
//   <name>/decode_step/    (T = 1, past = prompt length; the first generated token is fed)
//       inputs_embeds/0.bin            float32 [1, 1, hidden]
//       int64/attention_mask/0.bin     int64   [1, past + 1]
//       int64/position_ids/0.bin       int64   [1, 1]           = past
//       int8/attention_mask/0.bin      int8    [1, past + 1]
//       int8/position_ids/0.bin        int8    [1, 1]
//       past_key_values.<L>.key/0.bin / .value/0.bin   float32 [1, kv_heads, past, head_dim]   real KV from the prefill
//   <name>/manifest.txt  (names, dtypes, shapes, byte sizes)
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../core/args.hpp"
#include "../core/image.hpp"
#include "../core/prompt.hpp"
#include "../engine/vlm_pipeline.hpp"

namespace fs = std::filesystem;

namespace {

std::ostringstream g_manifest;
fs::path g_base;  // manifest paths are printed relative to this folder (the current picture's folder)

// Every tensor is stored as <input name>/0.bin (a folder named after the ONNX input, sample index 0 inside).
fs::path as_folder(const fs::path& p) { return p.parent_path() / p.stem() / "0.bin"; }

template <typename T>
void write_bin(const fs::path& name_path, const T* data, size_t count, const std::vector<int64_t>& shape, const char* dtype) {
    const fs::path p = as_folder(name_path);
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) throw std::runtime_error("cannot write " + p.string());
    g_manifest << fs::relative(p, g_base).generic_string() << "  " << dtype << " [";
    for (size_t i = 0; i < shape.size(); ++i) g_manifest << (i ? "," : "") << shape[i];
    g_manifest << "]  " << count * sizeof(T) << " bytes\n";
}

void write_kv(const fs::path& dir, const std::vector<vlm::KvView>& kv) {
    for (const auto& v : kv) {
        // view names are "past_key_values.<L>.key" / ".value"
        write_bin<float>(dir / (v.name + ".bin"), v.data, static_cast<size_t>(v.numel()), {1, v.heads, v.seq, v.head_dim}, "float32");
    }
}

// The attention mask only holds 0/1, so it also fits in int8 (1 byte per element) for toolchains without int64.
void write_mask_i8(const fs::path& p, const std::vector<int64_t>& mask) {
    std::vector<int8_t> u(mask.size());
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] != 0 && mask[i] != 1) throw std::runtime_error("attention_mask value does not fit in int8 as 0/1");
        u[i] = static_cast<int8_t>(mask[i]);
    }
    write_bin<int8_t>(p, u.data(), u.size(), {1, static_cast<int64_t>(u.size())}, "int8");
}

// Position ids fit in int8 only while every position is <= 127 (prompt + generated tokens); errors out otherwise.
void write_pos_i8(const fs::path& p, const std::vector<int64_t>& pos) {
    std::vector<int8_t> u(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) {
        if (pos[i] < 0 || pos[i] > 127) throw std::runtime_error("position id " + std::to_string(pos[i]) + " does not fit in int8 (max 127)");
        u[i] = static_cast<int8_t>(pos[i]);
    }
    write_bin<int8_t>(p, u.data(), u.size(), {1, static_cast<int64_t>(u.size())}, "int8");
}

}  // namespace

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    vlm::OrtOptions ort;
    ort.model_dir = args.get("model-dir", "models/SmolVLM-256M-Instruct");
    ort.variant = args.get("variant", "");
    const fs::path in_dir = args.get("input-dir", "input_images");
    const fs::path out_root = args.get("out-dir", "input_bin_images_amba/decoder_model_bin");
    const std::string prompt = args.get("prompt", "Describe this image in one sentence.");

    if (!fs::is_directory(in_dir)) throw std::runtime_error("input folder not found: " + in_dir.string());
    vlm::VlmPipeline pipe(ort.model_dir, vlm::make_ort_vision_encoder(ort), ort);
    const vlm::VlmConfig& cfg = pipe.config();
    vlm::OrtDecoder& dec = pipe.decoder();
    const int64_t hidden = dec.hidden();

    int n = 0;
    for (const auto& e : fs::directory_iterator(in_dir)) {
        std::string ext = e.path().extension().string();
        for (auto& c : ext) c = static_cast<char>(::tolower(static_cast<unsigned char>(c)));
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp") continue;
        const std::string name = e.path().stem().string();
        g_base = out_root / name;
        g_manifest.str("");
        g_manifest << "picture: " << e.path().filename().string() << "\nprompt : " << prompt << "\nhidden : " << hidden << "\n\n";

        // --- same steps as VlmPipeline::generate ---
        vlm::ImageU8 img = vlm::load_image(e.path().string());
        vlm::PixelInput px = vlm::preprocess(img, cfg.image_size, cfg.image_mean, cfg.image_std);
        vlm::ImageFeatures feats = pipe.encoder().encode(px);
        std::vector<int64_t> ids = vlm::vlm_prompt_ids(pipe.tokenizer(), cfg, prompt);
        std::vector<float> embeds = dec.embed(ids);
        int64_t k = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] != cfg.image_token_id) continue;
            std::memcpy(&embeds[i * hidden], &feats.data[k * hidden], hidden * sizeof(float));
            ++k;
        }
        if (k != feats.tokens) throw std::runtime_error("image token count != number of image features");
        const int64_t T = static_cast<int64_t>(ids.size());

        // --- prefill set (past is empty) ---
        const fs::path pre = out_root / name / "prefill";
        fs::create_directories(pre);
        std::vector<int64_t> mask(T, 1), pos(T);
        for (int64_t i = 0; i < T; ++i) pos[i] = i;
        write_bin<float>(pre / "inputs_embeds.bin", embeds.data(), embeds.size(), {1, T, hidden}, "float32");
        write_bin<int64_t>(pre / "int64" / "attention_mask.bin", mask.data(), mask.size(), {1, T}, "int64");
        write_mask_i8(pre / "int8" / "attention_mask.bin", mask);
        write_bin<int64_t>(pre / "int64" / "position_ids.bin", pos.data(), pos.size(), {1, T}, "int64");
        write_pos_i8(pre / "int8" / "position_ids.bin", pos);
        dec.reset();
        write_kv(pre, dec.kv_views());  // empty tensors -> 0-byte files, shape [1, kv_heads, 0, head_dim]

        // --- run the real prefill, then build the first decode step ---
        std::vector<float> logits = dec.forward(embeds.data(), T);
        const int64_t first = vlm::argmax(logits);
        std::vector<float> e1 = dec.embed({first});
        const int64_t past = dec.past_len();

        const fs::path st = out_root / name / "decode_step";
        fs::create_directories(st);
        std::vector<int64_t> mask1(past + 1, 1), pos1 = {past};
        write_bin<float>(st / "inputs_embeds.bin", e1.data(), e1.size(), {1, 1, hidden}, "float32");
        write_bin<int64_t>(st / "int64" / "attention_mask.bin", mask1.data(), mask1.size(), {1, past + 1}, "int64");
        write_mask_i8(st / "int8" / "attention_mask.bin", mask1);
        write_bin<int64_t>(st / "int64" / "position_ids.bin", pos1.data(), pos1.size(), {1, 1}, "int64");
        write_pos_i8(st / "int8" / "position_ids.bin", pos1);
        write_kv(st, dec.kv_views());

        g_manifest << "\nfirst generated token id: " << first << " (" << pipe.tokenizer().decode({first}, false) << ")\n";
        std::ofstream mf(out_root / name / "manifest.txt");
        mf << g_manifest.str();
        std::printf("%-12s prefill T=%lld, decode_step past=%lld, first token %lld '%s'  -> %s\n", name.c_str(), static_cast<long long>(T),
                    static_cast<long long>(past), static_cast<long long>(first), pipe.tokenizer().decode({first}, false).c_str(),
                    (out_root / name).string().c_str());
        ++n;
    }
    std::printf("%d picture(s) written under %s\n", n, out_root.string().c_str());
    return n > 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
