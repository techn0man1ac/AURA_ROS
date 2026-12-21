# AURA <-> Astrobee side-car package
#
#   make            build build/libaura_core.so (capacity for frames up to ~2000 px wide)
#   make flight     build build/libaura_core_flight.so with the exact flight capacity (128 cells)
#   make test       equivalence test against the original Hello_AURA.c (needs the AURA repo path)
#   make sanitize   ASan/UBSan run of the core on several frame sizes
#   make test-tools C spacing vs reference, ground truth of the evaluation tool (needs opencv)
#   make test-node  glue test of nodes/aura_node.py with stubbed rospy (no ROS needed)
#
CC       ?= gcc
CFLAGS   ?= -std=c99 -O2 -Wall -Wextra -pedantic -fPIC
AURA_SRC ?= $(HOME)/AURA/leon3_project_v_0_3/Hello_AURA.c
AURA_IMG ?= $(HOME)/AURA/leon3_project_v_0_3/image.bin
PYTHON   ?= python3

all: build/libaura_core.so

build/libaura_core.so: core/aura_core.c core/aura_core.h
	@mkdir -p build
	$(CC) $(CFLAGS) -shared -DAURA_CLOUD_MAX_GRID=256 -DAURA_MAX_ROI_GRID=256 core/aura_core.c -o $@

flight: build/libaura_core_flight.so
build/libaura_core_flight.so: core/aura_core.c core/aura_core.h
	@mkdir -p build
	$(CC) $(CFLAGS) -shared core/aura_core.c -o $@

test: build/libaura_core.so build/libaura_core_flight.so
	$(PYTHON) tests/test_equivalence.py --aura-src $(AURA_SRC) --aura-img $(AURA_IMG)

sanitize: build/libaura_core.so build/libaura_core_flight.so
	$(PYTHON) tests/test_sanitize.py $(AURA_IMG)

test-tools: build/libaura_core.so
	$(PYTHON) tests/test_spaced.py $(AURA_IMG)
	$(PYTHON) tests/test_eval_ground_truth.py

test-node: build/libaura_core.so
	$(PYTHON) tests/test_node_stub.py

clean:
	rm -rf build

.PHONY: all flight test sanitize test-node test-tools clean
