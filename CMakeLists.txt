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

# The evaluation counts bits at every node; every x86-64 since 2008 has the instruction
if (NOT MSVC AND NOT EMSCRIPTEN AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_compile_options(-mpopcnt)
endif()

# Core library — board, search, evaluation and EngineSession
# Free of console and file I/O so that it can also target WebAssembly
add_library(chess_core STATIC
    src/board.cpp
    src/movegen.cpp
    src/zobrist.cpp
    src/search.cpp
    src/see.cpp
    src/evaluate.cpp
    src/engine_session.cpp
    src/nn/network.cpp
)

target_include_directories(chess_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

# WebAssembly module — the C API over the core library, for a Web Worker.
# Single-threaded; everything below this block is native only
if (EMSCRIPTEN)
    set(API_EXPORTS ${PROJECT_SOURCE_DIR}/src/engine_api_exports.json)

    add_executable(chess_wasm src/engine_api.cpp)
    target_link_libraries(chess_wasm PRIVATE chess_core)
    # SIMD for the network's integer loops; every current browser supports it.
    # Optimising across files (-flto) makes the search about 6% faster
    target_compile_options(chess_core PRIVATE -O3 -flto -msimd128)
    target_compile_options(chess_wasm PRIVATE -O3 -flto)

    # STACK_SIZE: the deepest line is 127 alphaBeta + 12 quiesce frames, and one more for a
    # singular search. A frame holds three move lists and their scores, so allow 4 KB per
    # ply: a full line needs some 560 KB, far beyond the 64 KB default
    target_link_options(chess_wasm PRIVATE
        -O3
        -flto
        --no-entry
        -sMODULARIZE=1
        -sEXPORT_ES6=1
        -sEXPORT_NAME=createChessEngine
        -sENVIRONMENT=worker
        -sFILESYSTEM=0
        -sALLOW_MEMORY_GROWTH=1
        -sALLOW_TABLE_GROWTH=1
        -sSTACK_SIZE=1048576
        -sEXPORTED_FUNCTIONS=@${API_EXPORTS}
        -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString,addFunction,removeFunction,HEAPU8
    )
    set_target_properties(chess_wasm PROPERTIES
        OUTPUT_NAME chess-engine
        SUFFIX .js
        LINK_DEPENDS ${API_EXPORTS}
    )
    return()
endif()

# Native library — adds the UCI adapter, benchmark and weights file loading
# Tests link against this instead of the executable
add_library(chess_native STATIC
    src/uci.cpp
    src/search_pool.cpp
    src/bench.cpp
    src/nn/network_file.cpp
)
find_package(Threads REQUIRED)  # The UCI adapter searches on further threads
target_link_libraries(chess_native PUBLIC chess_core Threads::Threads)

# Main executable — links the library, provides the entry point
add_executable(chess_nn_eval src/main.cpp)
target_link_libraries(chess_nn_eval PRIVATE chess_native)

# Data tools, not part of the engine: features for tools/tune_eval.py, and self-play
option(BUILD_TOOLS "Build the tuning and training data tools" OFF)

if (BUILD_TOOLS)
    add_executable(eval_features tools/eval_features.cpp)
    target_link_libraries(eval_features PRIVATE chess_core)
    add_executable(datagen tools/datagen.cpp tools/datagen_main.cpp)
    target_link_libraries(datagen PRIVATE chess_native)
    if (UNIX)  # Reads its input through mmap
        add_executable(quiet_filter tools/quiet_filter.cpp tools/quiet_filter_main.cpp)
        target_link_libraries(quiet_filter PRIVATE chess_core Threads::Threads)
    endif()
endif()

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
        tests/test_see.cpp
        tests/test_evaluate.cpp
        tests/test_nn.cpp
        tests/test_uci.cpp
        tests/test_bench.cpp
        tests/test_engine_session.cpp
        tests/test_engine_api.cpp
        tests/test_datagen.cpp
        src/engine_api.cpp
        tools/datagen.cpp
    )
    target_include_directories(chess_tests PRIVATE tools)
    if (UNIX)
        target_sources(chess_tests PRIVATE tests/test_quiet_filter.cpp tools/quiet_filter.cpp)
    endif()

    target_link_libraries(chess_tests PRIVATE
        chess_native
        GTest::gtest_main
    )

    include(GoogleTest)
    gtest_discover_tests(chess_tests)
endif()
