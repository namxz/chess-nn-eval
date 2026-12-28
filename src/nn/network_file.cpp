#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#include "../../include/network.hpp"

namespace NN {

// =============================================================================
// Native weight loader: reads weights.bin from disk and reports on the console.
// Kept apart from network.cpp so that non-native builds need no file I/O.
// =============================================================================

bool Network::load(const std::string& path) {
    std::error_code ignored;
    std::ifstream file;
    // A directory can be opened too, but then throws when read
    if (std::filesystem::is_regular_file(path, ignored)) file.open(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[NN] Info: Could not open weights file at '" << path
                  << "'. Falling back to classical evaluation.\n";
        return false;
    }

    const std::vector<char> bytes{std::istreambuf_iterator<char>(file),
                                  std::istreambuf_iterator<char>()};

    switch (loadFromMemory(bytes.data(), bytes.size())) {
        case LoadResult::OK:
            std::cout << "[NN] Successfully loaded neural network weights from '" << path << "'.\n";
            return true;
        case LoadResult::BAD_MAGIC:
            std::cerr << "[NN] Error: Invalid weights file magic header in '" << path << "'.\n";
            return false;
        case LoadResult::BAD_VERSION: {
            uint32_t version = 0;  // Second header field, after the magic
            std::memcpy(&version, bytes.data() + sizeof(uint32_t), sizeof(version));
            std::cerr << "[NN] Error: Weights version mismatch (got " << version << ", expected "
                      << WEIGHTS_VERSION << " or " << BUCKETED_VERSION << ") in '" << path << "'.\n";
            return false;
        }
        case LoadResult::BAD_SIZE:
            std::cerr << "[NN] Error: Corrupted or truncated weights file in '" << path << "'.\n";
            return false;
        case LoadResult::BAD_VALUE:
            std::cerr << "[NN] Error: Invalid values in '" << path << "'.\n";
            return false;
    }
    return false;
}

} // namespace NN
