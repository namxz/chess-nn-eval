#include <charconv>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>

#include "quiet_filter.hpp"

namespace {

constexpr unsigned kMaxThreads = 256;
constexpr const char* kUsage = "usage: quiet_filter --in FOLDER --out FOLDER [--threads N]\n";

struct Options {
    std::string in;
    std::string out;
    unsigned threads{1};
};

bool parseOptions(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; i += 2) {
        const std::string_view name = argv[i];
        if (i + 1 >= argc) return false;
        const std::string_view value = argv[i + 1];
        if (name == "--in") options.in = value;
        else if (name == "--out") options.out = value;
        else if (name == "--threads") {
            const char* end = value.data() + value.size();
            const auto [last, error] = std::from_chars(value.data(), end, options.threads);
            if (error != std::errc{} || last != end) return false;
        } else {
            return false;
        }
    }
    return !options.in.empty() && !options.out.empty() && options.threads > 0 &&
           options.threads <= kMaxThreads;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseOptions(argc, argv, options)) {
        std::cerr << kUsage;
        return 2;
    }
    try {
        const quiet::Counts counts = quiet::filter(options.in, options.out, options.threads);
        const double share =
            counts.rows > 0
                ? 100.0 * static_cast<double>(counts.kept) / static_cast<double>(counts.rows)
                : 0.0;
        std::printf("%zu of %zu kept (%.1f%%)\n", counts.kept, counts.rows, share);
    } catch (const std::exception& error) {
        std::cerr << "quiet_filter: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
