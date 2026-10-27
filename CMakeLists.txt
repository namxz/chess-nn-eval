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

# Engine library — everything except main.cpp
# Tests link against this instead of the executable
add_library(chess_engine_lib STATIC
    src/bitboard.cpp
    src/board.cpp
    src/movegen.cpp
    src/zobrist.cpp
    src/search.cpp
    src/evaluate.cpp
    src/uci.cpp
    src/nn/network.cpp
)

target_include_directories(chess_engine_lib PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

# Main executable — links the library, provides the entry point
add_executable(chess_nn_eval src/main.cpp)
target_link_libraries(chess_nn_eval PRIVATE chess_engine_lib)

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
    )

    target_link_libraries(chess_tests PRIVATE
        chess_engine_lib
        GTest::gtest_main
    )

    include(GoogleTest)
    gtest_discover_tests(chess_tests)
endif()
