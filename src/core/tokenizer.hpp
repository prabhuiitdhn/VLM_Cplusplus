// Byte-level BPE tokenizer (GPT-2 / SmolLM2 style) that reads Hugging Face tokenizer.json directly.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vlm {

class Tokenizer {
public:
    static Tokenizer from_file(const std::string& tokenizer_json_path);

    std::vector<int64_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int64_t>& ids, bool skip_special = true) const;

    int64_t token_to_id(const std::string& token) const;  // -1 if unknown
    size_t vocab_size() const { return id_to_token_.size(); }

private:
    struct AddedToken {
        std::string content;
        int64_t id;
        bool special;
    };

    std::unordered_map<std::string, int64_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<bool> is_added_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, int> merge_rank_;  // "a b" -> rank
    std::vector<AddedToken> added_;                     // longest first
    bool split_digits_ = false;

    std::string byte_to_char_[256];
    std::unordered_map<std::string, uint8_t> char_to_byte_;
    mutable std::unordered_map<std::string, std::vector<int64_t>> cache_;

    void init_byte_tables();
    std::vector<std::string> pre_tokenize(const std::string& text) const;
    std::vector<int64_t> bpe(const std::string& piece) const;
    void encode_plain(const std::string& text, std::vector<int64_t>& out) const;
};

}  // namespace vlm
