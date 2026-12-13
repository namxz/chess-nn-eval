cmake_minimum_required(VERSION 3.20)
project(chess_nn_eval VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Treat warnings as errors so bad code never silently compiles
if (MSVC)
    add_compile_options(/W4 /WX)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Werror)
endif()

# Core library — board, search, evaluation and EngineSession
# Free of console and file I/O so that it can also target WebAssembly
add_library(chess_core STATIC
    src/bitboard.cpp
    src/board.cpp
    src/movegen.cpp
    src/zobrist.cpp
    src/search.cpp
    src/evaluate.cpp
    src/engine_session.cpp
    src/nn/network.cpp
)

target_include_directories(chess_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

# Native library — adds the UCI adapter and weights file loading
# Tests link against this instead of the executable
add_library(chess_native STATIC
    src/uci.cpp
    src/nn/network_file.cpp
)
target_link_libraries(chess_native PUBLIC chess_core)

# Main executable — links the library, provides the entry point
add_executable(chess_nn_eval src/main.cpp)
target_link_libraries(chess_nn_eval PRIVATE chess_native)

# Unit tests — pulled in automatically via FetchContent
option(BUILD_TESTS "Build unit tests" ON)

if (BUILD_TESTS)
    include(FetchContent)

    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.14.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()

    add_executable(chess_tests
        tests/test_bitboard.cpp
        tests/test_board.cpp
        tests/test_movegen.cpp
        tests/test_search.cpp
        tests/test_nn.cpp
        tests/test_uci.cpp
        tests/test_engine_session.cpp
    )

    target_link_libraries(chess_tests PRIVATE
        chess_native
        GTest::gtest_main
    )

    include(GoogleTest)
    gtest_discover_tests(chess_tests)
endif()
