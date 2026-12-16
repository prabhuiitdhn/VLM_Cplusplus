#include "prompt.hpp"

namespace vlm {

std::string vlm_prompt_text(const VlmConfig& cfg, const std::string& user_text) {
    std::string s = "<|im_start|>User:<fake_token_around_image><global-img>";
    for (int i = 0; i < cfg.image_seq_len; ++i) s += "<image>";
    s += "<fake_token_around_image>" + user_text + "<end_of_utterance>\nAssistant:";
    return s;
}

std::vector<int64_t> vlm_prompt_ids(const Tokenizer& tok, const VlmConfig& cfg, const std::string& user_text) {
    return tok.encode(vlm_prompt_text(cfg, user_text));
}

std::string chat_prompt_text(const std::string& user_text) {
    return "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
}

}  // namespace vlm
