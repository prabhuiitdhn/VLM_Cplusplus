// Mock OpenAI-compatible streaming server: lets you test the vLLM / TensorRT-LLM client files without a GPU server.
//   mock_openai_server [--port 8000] [--delay-ms 30]
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>

#include "client/httplib_first.hpp"
#include "core/args.hpp"

int main(int argc, char** argv) {
    vlm::Args a(argc, argv);
    const int port = a.geti("port", 8000), delay = a.geti("delay-ms", 30);
    httplib::Server svr;
    svr.Post("/v1/chat/completions", [delay](const httplib::Request& req, httplib::Response& res) {
        std::printf("request: %zu bytes (image data URL present: %s)\n", req.body.size(), req.body.find("data:image/") != std::string::npos ? "yes" : "NO");
        auto idx = std::make_shared<int>(0);
        res.set_chunked_content_provider("text/event-stream", [idx, delay](size_t, httplib::DataSink& sink) {
            static const char* words[] = {"A", " red", " house", " under", " a", " blue", " sky", "."};
            if (*idx < 8) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay));
                std::string ev = std::string("data: {\"choices\":[{\"delta\":{\"content\":\"") + words[*idx] + "\"}}]}\n\n";
                sink.write(ev.data(), ev.size());
                ++*idx;
            } else {
                const char* done = "data: [DONE]\n\n";
                sink.write(done, std::char_traits<char>::length(done));
                sink.done();
            }
            return true;
        });
    });
    std::printf("mock server on 127.0.0.1:%d\n", port);
    svr.listen("127.0.0.1", port);
    return 0;
}
