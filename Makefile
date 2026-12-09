CXX      := g++
CXXFLAGS := -std=c++17 -O3 -pthread -Wall -Wextra -Wpedantic -Iinclude
TARGET       := aegis-chess
TEST_BIN     := aegis-tests
TUNER_BIN    := aegis-tuner
TRAINER_BIN  := aegis-nnue-trainer

CORE_SRCS := \
	src/bitboard.cpp \
	src/zobrist.cpp \
	src/board.cpp \
	src/book.cpp \
	src/tb.cpp \
	src/movegen.cpp \
	src/eval.cpp \
	src/nnue.cpp \
	src/tt.cpp \
	src/search.cpp \
	src/uci.cpp

.PHONY: all test bench tuner nnue-trainer clean

all: $(TARGET)

$(TARGET): $(CORE_SRCS) src/main.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) src/main.cpp

$(TEST_BIN): $(CORE_SRCS) tests/test_engine.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tests/test_engine.cpp

$(TUNER_BIN): $(CORE_SRCS) tools/texel_tuner.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tools/texel_tuner.cpp

$(TRAINER_BIN): $(CORE_SRCS) tools/nnue_trainer.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tools/nnue_trainer.cpp

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(TARGET)
	./$(TARGET) bench

tuner: $(TUNER_BIN)

nnue-trainer: $(TRAINER_BIN)

clean:
	rm -f $(TARGET) $(TEST_BIN) $(TUNER_BIN) $(TRAINER_BIN)
