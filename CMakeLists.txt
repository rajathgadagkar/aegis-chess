cmake_minimum_required(VERSION 3.16)
project(AegisChess VERSION 3.8.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AEGIS_NATIVE "Enable native CPU optimizations (-march=native / -mcpu=native)" ON)
option(AEGIS_LTO "Enable Link-Time Optimization" ON)

find_package(Threads REQUIRED)

set(CORE_SOURCES
    src/bitboard.cpp
    src/zobrist.cpp
    src/board.cpp
    src/book.cpp
    src/tb.cpp
    src/movegen.cpp
    src/eval.cpp
    src/nnue.cpp
    src/tt.cpp
    src/search.cpp
    src/uci.cpp
)

add_library(aegis_core STATIC ${CORE_SOURCES})
target_include_directories(aegis_core PUBLIC include)
target_link_libraries(aegis_core PUBLIC Threads::Threads)
if(MSVC)
    target_compile_options(aegis_core PRIVATE /W4 /O2)
else()
    target_compile_options(aegis_core PRIVATE -Wall -Wextra -Wpedantic -O3)
    if(AEGIS_NATIVE)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
            target_compile_options(aegis_core PRIVATE -mcpu=native)
        else()
            target_compile_options(aegis_core PRIVATE -march=native)
        endif()
    endif()
    if(AEGIS_LTO)
        target_compile_options(aegis_core PRIVATE -flto)
        target_link_options(aegis_core INTERFACE -flto)
    endif()
endif()

add_executable(aegis-chess src/main.cpp)
target_link_libraries(aegis-chess PRIVATE aegis_core)

enable_testing()
add_executable(aegis-tests tests/test_engine.cpp)
target_link_libraries(aegis-tests PRIVATE aegis_core)
add_test(NAME AegisChessTests COMMAND aegis-tests)
