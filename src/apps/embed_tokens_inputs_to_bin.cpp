// Generates the input .bin files for embed_tokens.onnx (its only input is 'input_ids', int64 [batch, sequence]).
// Uses the same prompt builder and tokenizer as program 01, so the ids are exactly what the model sees at prefill.
//
//   embed_tokens_inputs_to_bin [--prompt "Describe this image in one sentence."] [--model-dir models/SmolVLM-256M-Instruct]
//                       [--out-dir input_bin_images_amba/embedding_token_bin] [--decode-token 533]
//
// Files (raw little-endian, no header). Each input is a FOLDER named after the ONNX input holding the sample as 0.bin, one dtype
// sub-folder per integer type:
//   prefill/int64/input_ids/0.bin     int64  [1, T]   the ONNX input exactly as declared (T = prompt length, 82 for the default prompt)
//   prefill/int32/input_ids/0.bin     int32  [1, T]   same values, for toolchains without int64
//   prefill/uint16/input_ids/0.bin    uint16 [1, T]   same values (vocab 49280 < 65536); fails if an id does not fit
//   decode_step/{int64,int32,uint16}/input_ids/0.bin   [1, 1]   one generated token, the shape used at every decode step (--decode-token)
//   manifest.txt                      names, dtypes, shapes, sizes, the prompt text and the ids
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../core/args.hpp"
#include "../core/config.hpp"
#include "../core/prompt.hpp"
#include "../core/tokenizer.hpp"

namespace fs = std::filesystem;

namespace {

std::ostringstream g_manifest;
fs::path g_base;  // manifest paths are printed relative to the output folder

template <typename T>
void write_ids(const fs::path& name_path, const std::vector<int64_t>& ids, const char* dtype) {
    const fs::path p = name_path.parent_path() / name_path.stem() / "0.bin";  // <input name>/0.bin
    fs::create_directories(p.parent_path());
    std::vector<T> v(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int64_t x = ids[i];
        if (x < static_cast<int64_t>(std::numeric_limits<T>::min()) || x > static_cast<int64_t>(std::numeric_limits<T>::max()))
            throw std::runtime_error("token id " + std::to_string(x) + " does not fit in " + dtype);
        v[i] = static_cast<T>(x);
    }
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    if (!f) throw std::runtime_error("cannot write " + p.string());
    g_manifest << fs::relative(p, g_base).generic_string() << "  " << dtype << " [1," << ids.size() << "]  " << v.size() * sizeof(T) << " bytes\n";
}

void write_all(const fs::path& dir, const std::vector<int64_t>& ids) {
    write_ids<int64_t>(dir / "int64" / "input_ids.bin", ids, "int64");
    write_ids<int32_t>(dir / "int32" / "input_ids.bin", ids, "int32");
    write_ids<uint16_t>(dir / "uint16" / "input_ids.bin", ids, "uint16");
}

}  // namespace

int main(int argc, char** argv) try {
    vlm::Args args(argc, argv);
    const fs::path model_dir = args.get("model-dir", "models/SmolVLM-256M-Instruct");
    const fs::path out_dir = args.get("out-dir", "input_bin_images_amba/embedding_token_bin");
    const std::string prompt = args.get("prompt", "Describe this image in one sentence.");
    const int64_t decode_token = args.geti("decode-token", 533);

    vlm::VlmConfig cfg = vlm::load_vlm_config(model_dir);
    vlm::Tokenizer tok = vlm::Tokenizer::from_file((model_dir / "tokenizer.json").string());
    const std::vector<int64_t> ids = vlm::vlm_prompt_ids(tok, cfg, prompt);

    fs::create_directories(out_dir);
    g_base = out_dir;
    g_manifest << "model        : onnx/embed_tokens.onnx  (input 'input_ids' int64 [batch_size, sequence_length] -> 'inputs_embeds' float32 [batch_size, sequence_length, "
               << cfg.hidden << "])\n"
               << "prompt text  : " << prompt << "\nsequence len : " << ids.size() << "\n\nfiles:\n";
    write_all(out_dir / "prefill", ids);
    write_all(out_dir / "decode_step", {decode_token});

    g_manifest << "\nids:\n";
    for (size_t i = 0; i < ids.size(); ++i) g_manifest << ids[i] << (i + 1 < ids.size() ? " " : "\n");
    g_manifest << "\nfull prompt text:\n" << vlm::vlm_prompt_text(cfg, prompt) << "\n";
    std::ofstream(out_dir / "manifest.txt") << g_manifest.str();

    std::printf("prompt: \"%s\"\nsequence length T = %zu\nwrote prefill/{int64,int32,uint16}/input_ids/0.bin (T=%zu) and decode_step/{int64,int32,uint16}/input_ids/0.bin (1 token = %lld) to %s\n",
                prompt.c_str(), ids.size(), ids.size(), static_cast<long long>(decode_token), out_dir.string().c_str());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
