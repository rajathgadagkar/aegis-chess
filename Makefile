CXX      := g++
NATIVE   ?= 1
LTO      ?= 1
UNAME_M  := $(shell uname -m)

ARCH_FLAGS :=
ifeq ($(NATIVE),1)
  ifeq ($(UNAME_M),arm64)
    ARCH_FLAGS := -mcpu=native
  else ifeq ($(UNAME_M),aarch64)
    ARCH_FLAGS := -mcpu=native
  else
    ARCH_FLAGS := -march=native
  endif
endif

LTO_FLAGS :=
ifeq ($(LTO),1)
  LTO_FLAGS := -flto
endif

CXXFLAGS := -std=c++17 -O3 $(ARCH_FLAGS) $(LTO_FLAGS) -pthread -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS  := $(LTO_FLAGS) -pthread
TARGET       := aegis-chess
TUNE_BIN     := aegis-tune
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

HEADERS := $(wildcard include/*.hpp)

.PHONY: all pgo tune test bench tuner nnue-trainer clean

all: $(TARGET)

$(TARGET): $(CORE_SRCS) $(HEADERS) src/main.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) src/main.cpp

pgo: $(CORE_SRCS) $(HEADERS) src/main.cpp
	@if $(CXX) --version 2>&1 | grep -qi clang; then \
		$(CXX) $(CXXFLAGS) -fprofile-instr-generate -o $(TARGET) $(CORE_SRCS) src/main.cpp && \
		LLVM_PROFILE_FILE="aegis.profraw" ./$(TARGET) bench > /dev/null && \
		(xcrun llvm-profdata merge -output=aegis.profdata aegis.profraw 2>/dev/null || llvm-profdata merge -output=aegis.profdata aegis.profraw) && \
		$(CXX) $(CXXFLAGS) -fprofile-instr-use=aegis.profdata -o $(TARGET) $(CORE_SRCS) src/main.cpp && \
		rm -f aegis.profraw aegis.profdata; \
	else \
		$(CXX) $(CXXFLAGS) -fprofile-generate -o $(TARGET) $(CORE_SRCS) src/main.cpp && \
		./$(TARGET) bench > /dev/null && \
		$(CXX) $(CXXFLAGS) -fprofile-use -o $(TARGET) $(CORE_SRCS) src/main.cpp && \
		rm -f *.gcda *.gcno; \
	fi

$(TUNE_BIN): $(CORE_SRCS) $(HEADERS) src/main.cpp
	$(CXX) $(CXXFLAGS) -DAEGIS_TUNE -o $@ $(CORE_SRCS) src/main.cpp

tune: $(TUNE_BIN)

$(TEST_BIN): $(CORE_SRCS) $(HEADERS) tests/test_engine.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tests/test_engine.cpp

$(TUNER_BIN): $(CORE_SRCS) $(HEADERS) tools/texel_tuner.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tools/texel_tuner.cpp

$(TRAINER_BIN): $(CORE_SRCS) $(HEADERS) tools/nnue_trainer.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tools/nnue_trainer.cpp

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(TARGET)
	./$(TARGET) bench

tuner: $(TUNER_BIN)

nnue-trainer: $(TRAINER_BIN)

clean:
	rm -f $(TARGET) $(TUNE_BIN) $(TEST_BIN) $(TUNER_BIN) $(TRAINER_BIN) aegis.profraw aegis.profdata *.gcda *.gcno
