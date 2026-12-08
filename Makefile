CXX      := g++
CXXFLAGS := -std=c++17 -O3 -pthread -Wall -Wextra -Wpedantic -Iinclude
TARGET   := aegis-chess
TEST_BIN := aegis-tests

CORE_SRCS := \
	src/bitboard.cpp \
	src/zobrist.cpp \
	src/board.cpp \
	src/movegen.cpp \
	src/eval.cpp \
	src/tt.cpp \
	src/search.cpp \
	src/uci.cpp

.PHONY: all test bench clean

all: $(TARGET)

$(TARGET): $(CORE_SRCS) src/main.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) src/main.cpp

$(TEST_BIN): $(CORE_SRCS) tests/test_engine.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tests/test_engine.cpp

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(TARGET)
	./$(TARGET) bench

clean:
	rm -f $(TARGET) $(TEST_BIN)
