// Tiny "--key value" / "--flag" command-line parser shared by all apps.
#pragma once
#include <map>
#include <string>

namespace vlm {

class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a.rfind("--", 0) != 0) continue;
            a = a.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) kv_[a] = argv[++i];
            else kv_[a] = "1";
        }
    }
    bool has(const std::string& k) const { return kv_.count(k) > 0; }
    std::string get(const std::string& k, const std::string& d = "") const {
        auto it = kv_.find(k);
        return it == kv_.end() ? d : it->second;
    }
    int geti(const std::string& k, int d) const { return has(k) ? std::stoi(kv_.at(k)) : d; }
    double getd(const std::string& k, double d) const { return has(k) ? std::stod(kv_.at(k)) : d; }

private:
    std::map<std::string, std::string> kv_;
};

}  // namespace vlm
