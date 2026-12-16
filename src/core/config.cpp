#include "config.hpp"

#include "json.hpp"

namespace vlm {
namespace fs = std::filesystem;

VlmConfig load_vlm_config(const fs::path& dir) {
    VlmConfig c;
    if (fs::exists(dir / "config.json")) {
        Json j = JsonParser::parse_file((dir / "config.json").string());
        const Json& t = j.has("text_config") ? j.at("text_config") : j;
        c.layers = static_cast<int>(t.get_int("num_hidden_layers", c.layers));
        c.heads = static_cast<int>(t.get_int("num_attention_heads", c.heads));
        c.kv_heads = static_cast<int>(t.get_int("num_key_value_heads", c.heads));
        c.hidden = static_cast<int>(t.get_int("hidden_size", c.hidden));
        c.head_dim = static_cast<int>(t.get_int("head_dim", c.hidden / c.heads));
        c.vocab = static_cast<int>(t.get_int("vocab_size", c.vocab));
        c.image_token_id = j.get_int("image_token_id", -1);
    }
    if (fs::exists(dir / "preprocessor_config.json")) {
        Json j = JsonParser::parse_file((dir / "preprocessor_config.json").string());
        if (j.has("max_image_size")) c.image_size = static_cast<int>(j.at("max_image_size").get_int("longest_edge", c.image_size));
        if (j.has("image_mean") && j.at("image_mean").a.size() == 3)
            for (int i = 0; i < 3; ++i) c.image_mean[i] = static_cast<float>(j.at("image_mean")[i].as_double());
        if (j.has("image_std") && j.at("image_std").a.size() == 3)
            for (int i = 0; i < 3; ++i) c.image_std[i] = static_cast<float>(j.at("image_std")[i].as_double());
    }
    if (fs::exists(dir / "processor_config.json")) {
        Json j = JsonParser::parse_file((dir / "processor_config.json").string());
        c.image_seq_len = static_cast<int>(j.get_int("image_seq_len", c.image_seq_len));
    }
    return c;
}

}  // namespace vlm
