// Self-checks for everything that does not need model files. Run: build/bin/test_core
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>

#include "core/image.hpp"
#include "core/json.hpp"
#include "core/tokenizer.hpp"
#include "quant/fp8.hpp"
#include "quant/int4.hpp"
#include "quant/int8.hpp"
#include "quant/kvcache.hpp"
#include "quant/safetensors.hpp"

static int g_fail = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) { std::printf("FAIL  %s:%d  %s\n", __FILE__, __LINE__, #cond); ++g_fail; } \
    } while (0)

static double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - b[i]) * (a[i] - b[i]); den += a[i] * a[i]; }
    return std::sqrt(num / den);
}

static std::string utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s += static_cast<char>(cp);
    else { s += static_cast<char>(0xC0 | (cp >> 6)); s += static_cast<char>(0x80 | (cp & 0x3F)); }
    return s;
}

static void test_json() {
    auto j = vlm::JsonParser::parse(R"({"a":[1,2.5,"x\u00e9\n"],"b":{"c":true,"d":null},"e":-3})");
    CHECK(j.at("a")[1].as_double() == 2.5);
    CHECK(j.at("a")[2].s == "x\xC3\xA9\n");
    CHECK(j.at("b").at("c").b);
    CHECK(j.at("e").as_int() == -3);
}

static void test_tokenizer() {
    // byte -> printable unicode table (GPT-2) so the synthetic vocab contains all 256 base symbols
    std::vector<std::string> b2u(256);
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        b2u[b] = utf8(keep ? b : 256 + n++);
    }
    auto esc = [](const std::string& s) {
        std::string o;
        for (char c : s) { if (c == '"' || c == '\\') o += '\\'; o += c; }
        return o;
    };
    std::string vocab = "{";
    int id = 0;
    for (int b = 0; b < 256; ++b) {
        vocab += std::string(id ? "," : "") + "\"" + esc(b2u[b]) + "\":" + std::to_string(id);
        ++id;
    }
    const std::string G = b2u[' '];
    std::vector<std::string> merged = {"he", "ll", "hell", "hello", G + "w", "or", G + "wor", "ld"};
    for (auto& m : merged) {
        vocab += ",\"" + m + "\":" + std::to_string(id);
        ++id;
    }
    vocab += "}";
    std::string merges = "[\"h e\",\"l l\",\"he ll\",\"hell o\",\"" + G + " w\",\"o r\",\"" + G + "w or\",\"l d\"]";
    std::string json = "{\"added_tokens\":[{\"id\":" + std::to_string(id) + ",\"content\":\"<s>\",\"special\":true}],"
                       "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Digits\",\"individual_digits\":true}]},"
                       "\"model\":{\"vocab\":" + vocab + ",\"merges\":" + merges + "}}";
    {
        std::ofstream f("test_tokenizer.json", std::ios::binary);
        f << json;
    }
    auto tok = vlm::Tokenizer::from_file("test_tokenizer.json");
    std::remove("test_tokenizer.json");

    auto ids = tok.encode("hello world");
    CHECK(ids.size() == 3);
    CHECK(ids.size() == 3 && ids[0] == tok.token_to_id("hello") && ids[1] == tok.token_to_id(G + "wor") &&
          ids[2] == tok.token_to_id("ld"));
    CHECK(tok.decode(tok.encode("hello world")) == "hello world");
    CHECK(tok.decode(tok.encode("x = 42, \xC3\xA9\n  ok")) == "x = 42, \xC3\xA9\n  ok");  // arbitrary bytes round-trip
    auto with_special = tok.encode("<s>hello");
    CHECK(with_special.size() == 2 && with_special[0] == tok.token_to_id("<s>"));
    CHECK(tok.decode(with_special, true) == "hello");
    CHECK(tok.encode("a123").size() == 4);  // digits split individually
}

static void test_image() {
    vlm::ImageU8 flat;
    flat.w = 37; flat.h = 23; flat.rgb.assign(static_cast<size_t>(37) * 23 * 3, 120);
    auto small = vlm::resize_lanczos(flat, 16, 16);
    bool ok = true;
    for (auto v : small.rgb) ok = ok && (v == 120);
    CHECK(ok);  // normalized weights keep constants constant
    auto big = vlm::resize_lanczos(flat, 90, 70);
    CHECK(big.w == 90 && big.h == 70);

    float mean[3] = {0.5f, 0.5f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.5f};
    auto px = vlm::preprocess(vlm::make_test_image(), 64, mean, sd);
    CHECK(px.chw.size() == 3u * 64 * 64);
    float mn = 9, mx = -9;
    for (float v : px.chw) { mn = std::min(mn, v); mx = std::max(mx, v); }
    CHECK(mn >= -1.0001f && mx <= 1.0001f);
    auto c = vlm::crop(vlm::make_test_image(), 600, 400, 200, 200);  // clamps at the border
    CHECK(c.w == 40 && c.h == 80);
}

static void test_int8() {
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int R = 32, C = 64;
    std::vector<float> w(R * C);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) w[r * C + c] = nd(rng) * (r == 0 ? 20.f : 0.5f);  // one row with a huge range
    auto pt = vlm::quantize_int8(w.data(), R, C, false);
    auto pc = vlm::quantize_int8(w.data(), R, C, true);
    CHECK(rel_err(w, vlm::dequantize(pc)) < rel_err(w, vlm::dequantize(pt)));

    // W8A8 GEMV vs float
    std::vector<float> x(C), y(R), yref(R, 0.f);
    for (auto& v : x) v = nd(rng);
    vlm::gemv_w8a8(pc, vlm::quantize_acts(x.data(), C), y.data());
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) yref[r] += w[r * C + c] * x[c];
    CHECK(rel_err(yref, y) < 0.05);

    // SmoothQuant: activation outlier channel ruins per-tensor activation quantization
    std::vector<float> xo = x, absmax(C, 1.f);
    xo[3] = 300.f; absmax[3] = 300.f;
    std::vector<float> yo(R, 0.f), ys(R), yq(R);
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) yo[r] += w[r * C + c] * xo[c];
    vlm::gemv_w8a8(pc, vlm::quantize_acts(xo.data(), C), yq.data());
    auto s = vlm::smooth_scales(absmax, w.data(), R, C, 0.5f);
    std::vector<float> ws(w), xs(xo);
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) ws[r * C + c] *= s[c];
    for (int c = 0; c < C; ++c) xs[c] /= s[c];
    vlm::gemv_w8a8(vlm::quantize_int8(ws.data(), R, C, true), vlm::quantize_acts(xs.data(), C), ys.data());
    CHECK(rel_err(yo, ys) < rel_err(yo, yq));
}

static void test_fp8() {
    using namespace vlm;
    CHECK(fp8_decode(fp8_encode(1.0f, e4m3()), e4m3()) == 1.0f);
    CHECK(fp8_decode(fp8_encode(448.f, e4m3()), e4m3()) == 448.f);
    CHECK(fp8_decode(fp8_encode(1000.f, e4m3()), e4m3()) == 448.f);       // saturates
    CHECK(fp8_decode(fp8_encode(-0.5f, e4m3()), e4m3()) == -0.5f);
    CHECK(fp8_decode(fp8_encode(57344.f, e5m2()), e5m2()) == 57344.f);
    CHECK(fp8_decode(0x01, e4m3()) == std::ldexp(1.f, -9));               // smallest subnormal
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(4096);
    for (auto& v : x) v = nd(rng);
    double e43 = rel_err(x, fp8_dequantize(fp8_quantize(x.data(), x.size(), e4m3()), e4m3()));
    double e52 = rel_err(x, fp8_dequantize(fp8_quantize(x.data(), x.size(), e5m2()), e5m2()));
    CHECK(e43 < 0.05 && e52 < 0.1 && e43 < e52);  // E4M3 has more mantissa -> more precision
}

static void test_int4() {
    using namespace vlm;
    const int R = 64, C = 128, G = 32, N = 256;
    std::mt19937 rng(2);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w(R * C), X(N * C);
    for (auto& v : w) v = nd(rng) * 0.1f;
    // correlated inputs with a few salient (large) channels, like real LLM activations
    for (int i = 0; i < N; ++i) {
        float common = nd(rng);
        for (int c = 0; c < C; ++c) X[i * C + c] = 0.7f * common + 0.7f * nd(rng) * ((c % 17 == 0) ? 8.f : 1.f);
    }
    auto rtn = quantize_rtn(w.data(), R, C, G);
    float alpha = -1;
    auto awq = quantize_awq(w.data(), R, C, G, X.data(), N, &alpha);
    auto gptq = quantize_gptq(w.data(), R, C, G, X.data(), N);
    double e_rtn = output_error(w.data(), dequantize(rtn).data(), R, C, X.data(), N);
    double e_awq = output_error(w.data(), dequantize(awq).data(), R, C, X.data(), N);
    double e_gptq = output_error(w.data(), dequantize(gptq).data(), R, C, X.data(), N);
    std::printf("      int4 output error  RTN=%.5f  AWQ=%.5f (alpha=%.2f)  GPTQ=%.5f\n", e_rtn, e_awq, alpha, e_gptq);
    CHECK(e_awq <= e_rtn * 1.0001);
    CHECK(e_gptq < e_rtn);

    CHECK(unpack_gptq(pack_gptq(rtn), R, C) == rtn.q);
    CHECK(unpack_awq(pack_awq(rtn), R, C) == rtn.q);

    std::vector<float> y(R), yref(R, 0.f), what = dequantize(awq);
    vlm::gemv_w4a16(awq, X.data(), y.data());
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) yref[r] += what[r * C + c] * X[c];
    CHECK(rel_err(yref, y) < 1e-4);
}

static void test_kv() {
    using namespace vlm;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int H = 3, S = 64, D = 64;
    std::vector<float> kv(H * S * D);
    for (auto& v : kv) v = nd(rng);
    auto a = kv, b = kv;
    fake_quant_kv(a.data(), H, S, D, 8, KvQuantMode::PerToken);
    fake_quant_kv(b.data(), H, S, D, 4, KvQuantMode::PerToken);
    CHECK(rel_err(kv, a) < 0.01);
    CHECK(rel_err(kv, b) > rel_err(kv, a));
    CHECK(kv_bytes_per_token(30, 3, 64, 2.0) == 2.0 * 30 * 3 * 64 * 2);
    auto rep = simulate_paging(64, 2048, 16, 1.0, 256);
    CHECK(rep.paged_waste_pct < rep.contiguous_waste_pct);
    CHECK(rep.blocks_with_prefix_sharing < rep.blocks_without);
    BlockAllocator al(4);
    int b0 = al.allocate(), b1 = al.allocate();
    al.share(b0);
    al.release(b0);
    CHECK(al.free_blocks() == 2);  // still referenced once
    al.release(b0); al.release(b1);
    CHECK(al.free_blocks() == 4);
}

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_json();      std::printf("json      done\n");
    test_tokenizer(); std::printf("tokenizer done\n");
    test_image();     std::printf("image     done\n");
    test_int8();      std::printf("int8      done\n");
    test_fp8();       std::printf("fp8       done\n");
    test_int4();      std::printf("int4      done\n");
    test_kv();        std::printf("kv        done\n");
    std::printf(g_fail ? "\n%d CHECK(S) FAILED\n" : "\nALL TESTS PASSED\n", g_fail);
    return g_fail ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("EXCEPTION: %s\n", e.what());
    return 2;
}
