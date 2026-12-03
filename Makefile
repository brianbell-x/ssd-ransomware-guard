# Zero-Training Ternary NVMe SSD Ransomware & Wiper Guard (ssd-ransomware-guard)
# End-to-end build, formal verification, constant-time benchmark & evaluation pipeline

CC ?= gcc
CFLAGS ?= -std=c11 -O3 -Wall -Wextra -Werror -pedantic -fno-math-errno

ifeq ($(OS),Windows_NT)
    ifneq ($(wildcard .venv/Scripts/python.exe),)
        PYTHON ?= .venv/Scripts/python.exe
    else
        PYTHON ?= python
    endif
    LIB_TARGET := c_engine/ssd_guard.dll
    SHARED_FLAGS := -shared
    BENCH_TARGET := c_engine/bench_constant_time.exe
else
    ifneq ($(wildcard .venv/bin/python),)
        PYTHON ?= .venv/bin/python
    else
        PYTHON ?= python3
    endif
    UNAME_S := $(shell uname -s 2>/dev/null || echo Linux)
    ifeq ($(UNAME_S),Darwin)
        LIB_TARGET := c_engine/libssd_guard.dylib
        SHARED_FLAGS := -dynamiclib -fPIC
    else
        LIB_TARGET := c_engine/libssd_guard.so
        SHARED_FLAGS := -shared -fPIC
    endif
    BENCH_TARGET := c_engine/bench_constant_time
endif

WEIGHTS_BIN := c_engine/weights.bin
WEIGHTS_HDR := c_engine/weights_blob.h

.PHONY: all weights c_lib bench test smt calibrate eval redteam redteam-qemu gate-inplace clean

all: weights c_lib bench test smt calibrate eval

weights:
	$(PYTHON) -m compiler.compile_weights

c_lib: $(WEIGHTS_HDR)
	$(CC) $(CFLAGS) $(SHARED_FLAGS) -o $(LIB_TARGET) c_engine/ssd_guard.c

bench: $(WEIGHTS_HDR)
	$(CC) $(CFLAGS) -o $(BENCH_TARGET) c_engine/bench_constant_time.c c_engine/ssd_guard.c
	$(PYTHON) -c "import subprocess, sys; sys.exit(subprocess.call(['./$(BENCH_TARGET)']))"

test: c_lib
	$(PYTHON) -m pytest verification/test_layer_circuits.py -v

smt: weights
	$(PYTHON) -m verification.smt_verify

calibrate: weights
	$(PYTHON) -m eval.calibrate_evt
	$(CC) $(CFLAGS) $(SHARED_FLAGS) -o $(LIB_TARGET) c_engine/ssd_guard.c
	$(CC) $(CFLAGS) -o $(BENCH_TARGET) c_engine/bench_constant_time.c c_engine/ssd_guard.c

eval: c_lib
	$(PYTHON) -m eval.run_full_eval

redteam: c_lib
	$(PYTHON) -m live_testbench.judge_harness

redteam-qemu: c_lib
	$(PYTHON) -m live_testbench.qemu_e2e $(SCENARIOS)

# Missing acceptance gate: benign in-place rewrites (recompression, restore-over-existing,
# snapshot commit) must not lock the drive down. Fails today on purpose; see PATCH_NOTES.md.
gate-inplace: c_lib
	$(PYTHON) -m pytest live_testbench/test_inplace_benign_gate.py -v

clean:
	$(PYTHON) -c "import glob, os; [os.remove(p) for pat in ['c_engine/libssd_guard.*', 'c_engine/ssd_guard.dll', 'c_engine/ssd_guard_*.dll', 'c_engine/*.lib', 'c_engine/*.exp', 'c_engine/*.obj', 'c_engine/bench_constant_time', 'c_engine/bench_constant_time.exe', 'c_engine/weights.bin'] for p in glob.glob(pat) if os.path.exists(p)]"
