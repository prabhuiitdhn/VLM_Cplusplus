#include "tokenizer.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "json.hpp"

namespace vlm {
namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += static_cast<char>(cp);
    else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
    else {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// Length in bytes of the UTF-8 sequence that starts with byte c.
size_t utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xE) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

enum class Cls { Space, Letter, Number, Other };

// Approximation of \p{L}/\p{N}: ASCII classes are exact, every non-ASCII code point counts as a letter.
Cls classify(unsigned char c) {
    if (c == ' ' || (c >= 9 && c <= 13)) return Cls::Space;
    if (c >= '0' && c <= '9') return Cls::Number;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80) return Cls::Letter;
    return Cls::Other;
}

}  // namespace

void Tokenizer::init_byte_tables() {
    // GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to 256+n.
    std::vector<int> keep;
    for (int b = 33; b <= 126; ++b) keep.push_back(b);
    for (int b = 161; b <= 172; ++b) keep.push_back(b);
    for (int b = 174; b <= 255; ++b) keep.push_back(b);
    bool is_kept[256] = {false};
    for (int b : keep) is_kept[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_kept[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
        std::string s;
        append_utf8(s, cp);
        byte_to_char_[b] = s;
        char_to_byte_[s] = static_cast<uint8_t>(b);
    }
}

Tokenizer Tokenizer::from_file(const std::string& path) {
    Json j = JsonParser::parse_file(path);
    Tokenizer t;
    t.init_byte_tables();

    const Json& model = j.at("model");
    for (const auto& kv : model.at("vocab").o) {
        int64_t id = kv.second.as_int();
        t.vocab_[kv.first] = id;
        if (static_cast<size_t>(id) >= t.id_to_token_.size()) t.id_to_token_.resize(id + 1);
        t.id_to_token_[id] = kv.first;
    }
    int rank = 0;
    for (const Json& m : model.at("merges").a) {
        // older tokenizers: "a b"; newer: ["a", "b"]
        std::string key = m.is_string() ? m.s : m[0].s + " " + m[1].s;
        t.merge_rank_.emplace(std::move(key), rank++);
    }
    if (j.has("added_tokens")) {
        for (const Json& a : j.at("added_tokens").a) {
            AddedToken at{a.at("content").s, a.at("id").as_int(), a.has("special") && a.at("special").b};
            t.vocab_[at.content] = at.id;
            if (static_cast<size_t>(at.id) >= t.id_to_token_.size()) t.id_to_token_.resize(at.id + 1);
            t.id_to_token_[at.id] = at.content;
            t.added_.push_back(std::move(at));
        }
        std::sort(t.added_.begin(), t.added_.end(),
                  [](const AddedToken& x, const AddedToken& y) { return x.content.size() > y.content.size(); });
    }
    t.is_added_.assign(t.id_to_token_.size(), false);
    t.is_special_.assign(t.id_to_token_.size(), false);
    for (const auto& a : t.added_) {
        t.is_added_[a.id] = true;
        t.is_special_[a.id] = a.special;
    }
    // SmolLM2 splits every digit on its own (Digits pre-tokenizer with individual_digits=true)
    if (j.has("pre_tokenizer")) {
        const Json& pt = j.at("pre_tokenizer");
        auto check = [&](const Json& x) {
            if (x.get_string("type", "") == "Digits" && x.has("individual_digits") && x.at("individual_digits").b)
                t.split_digits_ = true;
        };
        check(pt);
        if (pt.has("pretokenizers")) for (const Json& x : pt.at("pretokenizers").a) check(x);
    }
    return t;
}

int64_t Tokenizer::token_to_id(const std::string& token) const {
    auto it = vocab_.find(token);
    return it == vocab_.end() ? -1 : it->second;
}

// Hand-written equivalent of the GPT-2 regex:
// 's|'t|'re|'ve|'m|'ll|'d| ?L+| ?N+| ?[^\sLN]+|\s+(?!\S)|\s+
std::vector<std::string> Tokenizer::pre_tokenize(const std::string& s) const {
    std::vector<std::string> out;
    const size_t n = s.size();
    size_t i = 0;
    auto cls_at = [&](size_t k) { return classify(static_cast<unsigned char>(s[k])); };
    while (i < n) {
        if (s[i] == '\'') {
            static const char* contr[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
            bool hit = false;
            for (const char* c : contr) {
                size_t l = std::char_traits<char>::length(c);
                if (s.compare(i, l, c) == 0) { out.emplace_back(s, i, l); i += l; hit = true; break; }
            }
            if (hit) continue;
        }
        size_t k = i;
        if (s[i] == ' ' && i + 1 < n && cls_at(i + 1) != Cls::Space) k = i + 1;
        else if (cls_at(i) == Cls::Space) {
            size_t j = i;
            while (j < n && cls_at(j) == Cls::Space) ++j;
            size_t end = (j == n || j - i == 1) ? j : j - 1;  // leave one space for the next word
            out.emplace_back(s, i, end - i);
            i = end;
            continue;
        }
        Cls c = cls_at(k);
        size_t j = k;
        if (c == Cls::Number && split_digits_) {
            ++j;
        } else {
            while (j < n && cls_at(j) == c) ++j;  // UTF-8 bytes >= 0x80 all classify as Letter
        }
        out.emplace_back(s, i, j - i);
        i = j;
    }
    return out;
}

std::vector<int64_t> Tokenizer::bpe(const std::string& piece) const {
    auto cached = cache_.find(piece);
    if (cached != cache_.end()) return cached->second;

    std::vector<std::string> sym;
    for (unsigned char b : piece) sym.push_back(byte_to_char_[b]);

    while (sym.size() > 1) {
        int best = std::numeric_limits<int>::max();
        size_t at = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
            if (it != merge_rank_.end() && it->second < best) { best = it->second; at = i; }
        }
        if (best == std::numeric_limits<int>::max()) break;
        sym[at] += sym[at + 1];
        sym.erase(sym.begin() + at + 1);
    }
    std::vector<int64_t> ids;
    for (const auto& s : sym) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) ids.push_back(it->second);
    }
    cache_[piece] = ids;
    return ids;
}

void Tokenizer::encode_plain(const std::string& text, std::vector<int64_t>& out) const {
    for (const auto& piece : pre_tokenize(text)) {
        auto ids = bpe(piece);
        out.insert(out.end(), ids.begin(), ids.end());
    }
}

std::vector<int64_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int64_t> out;
    size_t seg_start = 0, i = 0;
    while (i < text.size()) {
        const AddedToken* hit = nullptr;
        if (text[i] == '<') {
            for (const auto& a : added_)
                if (text.compare(i, a.content.size(), a.content) == 0) { hit = &a; break; }
        }
        if (!hit) { ++i; continue; }
        if (i > seg_start) encode_plain(text.substr(seg_start, i - seg_start), out);
        out.push_back(hit->id);
        i += hit->content.size();
        seg_start = i;
    }
    if (seg_start < text.size()) encode_plain(text.substr(seg_start), out);
    return out;
}

std::string Tokenizer::decode(const std::vector<int64_t>& ids, bool skip_special) const {
    std::string out;
    for (int64_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) continue;
        const std::string& tok = id_to_token_[id];
        if (is_added_[id]) {
            if (!(skip_special && is_special_[id])) out += tok;
            continue;
        }
        for (size_t p = 0; p < tok.size();) {
            size_t l = utf8_len(static_cast<unsigned char>(tok[p]));
            auto it = char_to_byte_.find(tok.substr(p, l));
            if (it != char_to_byte_.end()) out += static_cast<char>(it->second);
            p += l;
        }
    }
    return out;
}

}  // namespace vlm
