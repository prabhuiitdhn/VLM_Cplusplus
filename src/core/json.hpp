// Minimal JSON reader (no dependencies). Enough for tokenizer.json, config.json and safetensors headers.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vlm {

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::map<std::string, Json> o;

    bool is_null() const { return type == Type::Null; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }
    bool has(const std::string& k) const { return type == Type::Object && o.count(k) > 0; }

    const Json& at(const std::string& k) const {
        auto it = o.find(k);
        if (it == o.end()) throw std::runtime_error("json: missing key '" + k + "'");
        return it->second;
    }
    const Json& operator[](size_t i) const { return a.at(i); }
    int64_t as_int(int64_t dflt = 0) const { return type == Type::Number ? static_cast<int64_t>(n) : dflt; }
    double as_double(double dflt = 0) const { return type == Type::Number ? n : dflt; }
    const std::string& as_string() const { return s; }
    int64_t get_int(const std::string& k, int64_t dflt) const { return has(k) ? at(k).as_int(dflt) : dflt; }
    std::string get_string(const std::string& k, const std::string& dflt) const {
        return has(k) && at(k).is_string() ? at(k).s : dflt;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : p_(text.data()), end_(text.data() + text.size()) {}

    static Json parse(const std::string& text) {
        JsonParser jp(text);
        Json v = jp.value();
        jp.skip_ws();
        return v;
    }
    static Json parse_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        return parse(ss.str());
    }

private:
    const char* p_;
    const char* end_;

    [[noreturn]] void fail(const char* msg) { throw std::runtime_error(std::string("json parse error: ") + msg); }
    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\t' || *p_ == '\r')) ++p_;
    }
    bool match(const char* lit) {
        size_t n = std::char_traits<char>::length(lit);
        if (static_cast<size_t>(end_ - p_) >= n && std::string(p_, n) == lit) {
            p_ += n;
            return true;
        }
        return false;
    }

    Json value() {
        skip_ws();
        if (p_ >= end_) fail("unexpected end");
        Json v;
        char c = *p_;
        if (c == '{') {
            ++p_;
            v.type = Json::Type::Object;
            skip_ws();
            if (*p_ == '}') { ++p_; return v; }
            while (true) {
                skip_ws();
                std::string key = string_literal();
                skip_ws();
                if (*p_++ != ':') fail("expected ':'");
                v.o.emplace(std::move(key), value());
                skip_ws();
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == '}') { ++p_; break; }
                fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            ++p_;
            v.type = Json::Type::Array;
            skip_ws();
            if (*p_ == ']') { ++p_; return v; }
            while (true) {
                v.a.push_back(value());
                skip_ws();
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == ']') { ++p_; break; }
                fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            v.type = Json::Type::String;
            v.s = string_literal();
        } else if (match("true")) {
            v.type = Json::Type::Bool; v.b = true;
        } else if (match("false")) {
            v.type = Json::Type::Bool; v.b = false;
        } else if (match("null")) {
            v.type = Json::Type::Null;
        } else {
            char* e = nullptr;
            v.n = std::strtod(p_, &e);
            if (e == p_) fail("bad token");
            p_ = e;
            v.type = Json::Type::Number;
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    uint32_t hex4() {
        if (end_ - p_ < 4) fail("bad \\u escape");
        uint32_t v = static_cast<uint32_t>(std::strtoul(std::string(p_, 4).c_str(), nullptr, 16));
        p_ += 4;
        return v;
    }

    std::string string_literal() {
        if (*p_ != '"') fail("expected string");
        ++p_;
        std::string out;
        while (p_ < end_ && *p_ != '"') {
            if (*p_ != '\\') { out += *p_++; continue; }
            ++p_;
            char e = *p_++;
            switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out += e;  // \" \\ \/
            }
        }
        if (p_ >= end_) fail("unterminated string");
        ++p_;
        return out;
    }
};

}  // namespace vlm
