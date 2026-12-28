#include <iostream>
#include <string_view>

#include "../include/bench.hpp"
#include "../include/uci.hpp"

// =============================================================================
// Main Entry Point
// =============================================================================

int main(int argc, char* argv[]) {
    // Optimize standard I/O streams for high-throughput pipe communication
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    // "bench [depth]" runs once and exits, for scripts
    if (argc > 1 && std::string_view(argv[1]) == "bench") {
        runBench(parseBenchDepth(argc > 2 ? argv[2] : ""), std::cout);
        return 0;
    }

    // Instantiate engine controller and start the UCI listener loop
    UCI uci;
    uci.loop();

    return 0;
}
