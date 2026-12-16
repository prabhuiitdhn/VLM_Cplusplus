// Streaming client for OpenAI-compatible multimodal servers (vLLM `vllm serve`, TensorRT-LLM `trtllm-serve`, Triton, ...).
// Measures TTFT (time to first streamed token chunk) and chunks/s from the client side.
#pragma once
#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#endif
#include "httplib.h"  // must come before anything that includes <windows.h>

#include <chrono>
#include <fstream>
#include <sstream>
#include <string>

#include "../core/image.hpp"
#include "../core/json.hpp"
#include "../core/metrics.hpp"

namespace vlm {

struct ChatResult {
    std::string text;
    double ttft_ms = 0, total_ms = 0;
    int chunks = 0;
    int status = 0;
    std::string error;
    double chunks_per_s() const { return chunks > 1 && total_ms > ttft_ms ? (chunks - 1) / ((total_ms - ttft_ms) / 1000.0) : 0.0; }
};

inline std::string base64(const std::string& in) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8) | static_cast<uint8_t>(in[i + 2]);
        out += tbl[v >> 18]; out += tbl[(v >> 12) & 63]; out += tbl[(v >> 6) & 63]; out += tbl[v & 63];
    }
    if (i + 1 == in.size()) {
        uint32_t v = static_cast<uint8_t>(in[i]) << 16;
        out += tbl[v >> 18]; out += tbl[(v >> 12) & 63]; out += "==";
    } else if (i + 2 == in.size()) {
        uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8);
        out += tbl[v >> 18]; out += tbl[(v >> 12) & 63]; out += tbl[(v >> 6) & 63]; out += '=';
    }
    return out;
}

inline std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += static_cast<char>(c); }
        else if (c == '\n') o += "\\n";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += static_cast<char>(c);
    }
    return o;
}

inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// image_path: .jpg/.png file (sent as a data: URL). Empty -> the built-in synthetic scene is written to a temp PNG.
inline ChatResult chat_with_image(const std::string& host, int port, const std::string& model, std::string image_path,
                                  const std::string& prompt, int max_tokens, const std::string& api_key = "") {
    ChatResult r;
    if (image_path.empty()) {
        image_path = "client_test_image.png";
        save_png(image_path, make_test_image());
    }
    const bool jpeg = image_path.size() > 4 && (image_path.substr(image_path.size() - 4) == ".jpg" || image_path.substr(image_path.size() - 5) == ".jpeg");
    const std::string url = std::string("data:image/") + (jpeg ? "jpeg" : "png") + ";base64," + base64(read_file(image_path));
    const std::string body = "{\"model\":\"" + json_escape(model) + "\",\"max_tokens\":" + std::to_string(max_tokens) +
                             ",\"temperature\":0,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":["
                             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + url + "\"}},"
                             "{\"type\":\"text\",\"text\":\"" + json_escape(prompt) + "\"}]}]}";

    httplib::Client cli(host, port);
    cli.set_read_timeout(300);
    httplib::Headers headers;
    if (!api_key.empty()) headers.emplace("Authorization", "Bearer " + api_key);

    Timer t;
    std::string pending;
    auto on_data = [&](const char* data, size_t len) {
        pending.append(data, len);
        size_t pos;
        while ((pos = pending.find("\n\n")) != std::string::npos) {
            std::string ev = pending.substr(0, pos);
            pending.erase(0, pos + 2);
            if (ev.rfind("data:", 0) != 0) continue;
            std::string payload = ev.substr(5);
            while (!payload.empty() && payload[0] == ' ') payload.erase(0, 1);
            if (payload == "[DONE]") continue;
            try {
                Json j = JsonParser::parse(payload);
                if (!j.has("choices") || j.at("choices").a.empty()) continue;
                const Json& ch = j.at("choices")[0];
                if (!ch.has("delta") || !ch.at("delta").has("content") || !ch.at("delta").at("content").is_string()) continue;
                if (r.chunks == 0) r.ttft_ms = t.ms();
                ++r.chunks;
                r.text += ch.at("delta").at("content").s;
            } catch (const std::exception&) { /* partial or non-JSON keep-alive line */ }
        }
        return true;
    };
    auto res = cli.Post("/v1/chat/completions", headers, body, "application/json", on_data);
    r.total_ms = t.ms();
    if (!res) r.error = std::string("HTTP error: ") + httplib::to_string(res.error()) + " (is the server running at " + host + ":" + std::to_string(port) + "?)";
    else { r.status = res->status; if (res->status != 200) r.error = "HTTP " + std::to_string(res->status) + ": " + res->body.substr(0, 300); }
    return r;
}

inline void print_chat_result(const char* label, const ChatResult& r) {
    if (!r.error.empty()) { std::printf("%s: %s\n", label, r.error.c_str()); return; }
    std::printf("\n== %s ==\nclient TTFT : %.1f ms\nstream rate : %.1f chunks/s (~tokens/s)\ntotal       : %.1f ms (%d chunks)\n\nTEXT: %s\n",
                label, r.ttft_ms, r.chunks_per_s(), r.total_ms, r.chunks, r.text.c_str());
}

}  // namespace vlm
