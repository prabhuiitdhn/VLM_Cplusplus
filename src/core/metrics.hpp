// Timing and memory helpers shared by every inference file.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

namespace vlm {

class Timer {
public:
    Timer() : t0_(std::chrono::steady_clock::now()) {}
    void reset() { t0_ = std::chrono::steady_clock::now(); }
    double ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
    }

private:
    std::chrono::steady_clock::time_point t0_;
};

struct Stats {
    double median = 0, p95 = 0, min = 0, mean = 0;
    size_t n = 0;
};

inline Stats summarize(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.n = v.size();
    s.min = v.front();
    s.median = v[v.size() / 2];
    s.p95 = v[std::min(v.size() - 1, static_cast<size_t>(0.95 * (v.size() - 1) + 0.5))];
    double sum = 0;
    for (double x : v) sum += x;
    s.mean = sum / v.size();
    return s;
}

// Peak resident memory of this process in MB (0 if unavailable).
inline double peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
#else
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            long kb;
            if (std::sscanf(line, "VmHWM: %ld kB", &kb) == 1) { std::fclose(f); return kb / 1024.0; }
        }
        std::fclose(f);
    }
#endif
    return 0.0;
}

// One result record of a generation run; every inference file prints the same table.
struct RunMetrics {
    std::string label;
    double preprocess_ms = 0, vision_ms = 0, prefill_ms = 0, ttft_ms = 0, decode_ms = 0;
    int prompt_tokens = 0, new_tokens = 0;
    double peak_mb = 0;

    double decode_tps() const { return new_tokens > 1 ? (new_tokens - 1) / (decode_ms / 1000.0) : 0.0; }
    void print() const {
        std::printf("\n== %s ==\n", label.c_str());
        std::printf("preprocess   : %8.2f ms\n", preprocess_ms);
        std::printf("vision enc   : %8.2f ms\n", vision_ms);
        std::printf("prefill      : %8.2f ms  (%d prompt tokens)\n", prefill_ms, prompt_tokens);
        std::printf("TTFT         : %8.2f ms\n", ttft_ms);
        std::printf("decode       : %8.2f tok/s (%d new tokens)\n", decode_tps(), new_tokens);
        std::printf("peak RSS     : %8.1f MB\n", peak_mb);
    }
};

}  // namespace vlm
