#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "datagen.hpp"

namespace {

constexpr auto kStatusInterval = std::chrono::seconds(30);
constexpr auto kPollInterval = std::chrono::milliseconds(100);
constexpr uint64_t kMaxThreads = 256;

constexpr const char* kUsage =
    "usage: datagen --out FILE_PREFIX --weights weights.bin (--positions N | --games N)\n"
    "               [--threads N] [--nodes N] [--seed S]\n"
    "The same seed plays the same games again, whatever the prefix: use a new one per run\n";

struct Options {
    std::string out;
    std::string weights;
    uint64_t threads{1};
    uint64_t nodes{5000};
    uint64_t seed{1};
    uint64_t positions{0};  // 0: no limit
    uint64_t games{0};
};

struct Totals {
    std::atomic<uint64_t> positions{0};
    std::array<std::atomic<uint64_t>, 3> results{};  // By White's result
    std::atomic<uint64_t> running{0};
    std::atomic<bool> failed{false};
};

std::atomic<bool> stopRequested{false};  // Lock-free, so a signal handler may set it

extern "C" void requestStop(int) { stopRequested = true; }

bool parseNumber(std::string_view text, uint64_t& value) {
    const char* end = text.data() + text.size();
    const auto [last, error] = std::from_chars(text.data(), end, value);
    return error == std::errc{} && last == end;
}

bool parseOptions(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; i += 2) {
        const std::string_view name = argv[i];
        if (i + 1 >= argc) return false;
        const char* value = argv[i + 1];
        bool ok = true;
        if (name == "--out") options.out = value;
        else if (name == "--weights") options.weights = value;
        else if (name == "--threads") ok = parseNumber(value, options.threads);
        else if (name == "--nodes") ok = parseNumber(value, options.nodes);
        else if (name == "--seed") ok = parseNumber(value, options.seed);
        else if (name == "--positions") ok = parseNumber(value, options.positions);
        else if (name == "--games") ok = parseNumber(value, options.games);
        else ok = false;
        if (!ok) return false;
    }
    return !options.out.empty() && !options.weights.empty() && options.nodes > 0 &&
           options.threads > 0 && options.threads <= kMaxThreads &&
           (options.positions > 0 || options.games > 0);
}

void work(const Options& options, const NN::Network& network, uint64_t thread,
          const std::string& path, std::FILE* file, Totals& totals) {
    datagen::Player player(&network, static_cast<long long>(options.nodes));
    // Each thread has its own share of the games, so its file does not depend on timing
    const uint64_t quota =
        options.games / options.threads + (thread < options.games % options.threads ? 1 : 0);
    uint64_t finished = 0;
    uint64_t bytes = 0;
    for (uint64_t number = 0; !stopRequested; ++number) {
        if (options.games > 0 && finished >= quota) break;
        if (options.positions > 0 && totals.positions >= options.positions) break;

        const auto game =
            player.play(datagen::gameSeed(options.seed, thread, number), &stopRequested);
        if (!game) continue;

        // Unbuffered, a whole game goes to the file in one write
        const size_t size = game->records.size() * datagen::kRecordSize;
        if (size > 0 && std::fwrite(game->records.data(), 1, size, file) != size) {
            std::cerr << "datagen: cannot write " << path << "\n";
            std::error_code ignored;
            std::filesystem::resize_file(path, bytes, ignored);  // No half record
            totals.failed = true;
            stopRequested = true;
            break;
        }
        bytes += size;
        ++finished;
        totals.positions += game->records.size();
        ++totals.results[static_cast<size_t>(game->whiteResult)];
    }
    --totals.running;
}

void printStatus(const Totals& totals, double seconds) {
    const uint64_t black = totals.results[datagen::kBlackWins];
    const uint64_t draws = totals.results[datagen::kDraw];
    const uint64_t white = totals.results[datagen::kWhiteWins];
    const uint64_t games = black + draws + white;
    const uint64_t positions = totals.positions;
    const double share = games > 0 ? 100.0 / static_cast<double>(games) : 0.0;
    std::printf("games %llu  positions %llu  pos/s %.0f  W/D/L %.1f/%.1f/%.1f%%\n",
                static_cast<unsigned long long>(games),
                static_cast<unsigned long long>(positions),
                seconds > 0 ? static_cast<double>(positions) / seconds : 0.0,
                share * static_cast<double>(white), share * static_cast<double>(draws),
                share * static_cast<double>(black));
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseOptions(argc, argv, options)) {
        std::cerr << kUsage;
        return 2;
    }

    const auto network = std::make_unique<NN::Network>();
    if (!network->load(options.weights)) return 1;

    // Every file is made before any game, so that a clash costs nothing
    std::vector<std::string> paths;
    std::vector<std::FILE*> files;
    for (uint64_t t = 0; t < options.threads; ++t) {
        const std::string path = options.out + "_" + std::to_string(options.seed) + "_" +
                                 std::to_string(t) + ".bin";
        std::FILE* file = std::fopen(path.c_str(), "wbx");  // x: never overwrite
        if (!file) {
            std::cerr << "datagen: cannot create " << path << " (does it exist?)\n";
            for (std::FILE* open : files) std::fclose(open);
            for (const std::string& made : paths) std::remove(made.c_str());
            return 1;
        }
        std::setvbuf(file, nullptr, _IONBF, 0);
        paths.push_back(path);
        files.push_back(file);
    }

    std::signal(SIGINT, requestStop);
    std::signal(SIGTERM, requestStop);

    Totals totals;
    totals.running = options.threads;
    const auto start = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };

    std::vector<std::thread> workers;
    for (uint64_t t = 0; t < options.threads; ++t) {
        workers.emplace_back(work, std::cref(options), std::cref(*network), t,
                             std::cref(paths[t]), files[t], std::ref(totals));
    }
    auto nextStatus = start + kStatusInterval;
    while (totals.running > 0) {
        std::this_thread::sleep_for(kPollInterval);
        if (std::chrono::steady_clock::now() >= nextStatus) {
            printStatus(totals, elapsed());
            nextStatus += kStatusInterval;
        }
    }
    for (std::thread& worker : workers) worker.join();
    for (std::FILE* file : files) {
        if (std::fclose(file) != 0) totals.failed = true;
    }
    printStatus(totals, elapsed());
    return totals.failed ? 1 : 0;
}
