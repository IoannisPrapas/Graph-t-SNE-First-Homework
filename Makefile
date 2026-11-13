CC ?= gcc
CILKCC ?= /opt/opencilk-3.0.0/bin/clang
CSTD := -std=gnu11
WARN := -Wall -Wextra -Wpedantic
OPT ?= -O3
INCLUDES := -Iinclude -Istarter $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)
SRC := src/main.c src/parallel.c src/probability.c src/attraction.c src/quadtree.c src/repulsion.c src/gradient.c starter/data.c
BENCH_SRC := src/repulsion_bench.c src/parallel.c src/quadtree.c src/repulsion.c starter/data.c
TEST_SRC := tests/test_core.c src/parallel.c src/probability.c src/attraction.c src/quadtree.c src/repulsion.c src/gradient.c
COMMON := $(CSTD) $(WARN) $(OPT) $(INCLUDES)
.PHONY: all seq pthreads openmp opencilk test repulsion-bench-seq repulsion-bench-pthreads repulsion-bench-openmp repulsion-bench-opencilk clean
all: seq pthreads openmp opencilk
seq: build/tsne-seq
pthreads: build/tsne-pthreads
openmp: build/tsne-openmp
opencilk: build/tsne-opencilk
repulsion-bench-seq: build/repulsion-bench-seq
repulsion-bench-pthreads: build/repulsion-bench-pthreads
repulsion-bench-openmp: build/repulsion-bench-openmp
repulsion-bench-opencilk: build/repulsion-bench-opencilk
build:
	mkdir -p build
build/tsne-seq: $(SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_SEQ $(SRC) -o $@ $(MATIO_LIBS) -lm
build/tsne-pthreads: $(SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_PTHREADS $(SRC) -pthread -o $@ $(MATIO_LIBS) -lm
build/tsne-openmp: $(SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_OPENMP -fopenmp $(SRC) -o $@ $(MATIO_LIBS) -lm
build/tsne-opencilk: $(SRC) include/tsne.h starter/data.h | build
	$(CILKCC) $(COMMON) -DBACKEND_OPENCILK -fopencilk $(SRC) -o $@ $(MATIO_LIBS) -lm
test: test-seq test-pthreads test-openmp test-opencilk
.PHONY: test-seq test-pthreads test-openmp test-opencilk
test-seq: build/test-seq
	./build/test-seq
test-pthreads: build/test-pthreads
	./build/test-pthreads
test-openmp: build/test-openmp
	./build/test-openmp
test-opencilk: build/test-opencilk
	./build/test-opencilk
build/test-seq: $(TEST_SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_SEQ $(TEST_SRC) -o $@ -lm
build/test-pthreads: $(TEST_SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_PTHREADS $(TEST_SRC) -pthread -o $@ -lm
build/test-openmp: $(TEST_SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_OPENMP -fopenmp $(TEST_SRC) -o $@ -lm
build/test-opencilk: $(TEST_SRC) include/tsne.h starter/data.h | build
	$(CILKCC) $(COMMON) -DBACKEND_OPENCILK -fopencilk $(TEST_SRC) -o $@ -lm
build/repulsion-bench-seq: $(BENCH_SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_SEQ $(BENCH_SRC) -o $@ $(MATIO_LIBS) -lm
build/repulsion-bench-pthreads: $(BENCH_SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_PTHREADS $(BENCH_SRC) -pthread -o $@ $(MATIO_LIBS) -lm
build/repulsion-bench-openmp: $(BENCH_SRC) include/tsne.h starter/data.h | build
	$(CC) $(COMMON) -DBACKEND_OPENMP -fopenmp $(BENCH_SRC) -o $@ $(MATIO_LIBS) -lm
build/repulsion-bench-opencilk: $(BENCH_SRC) include/tsne.h starter/data.h | build
	$(CILKCC) $(COMMON) -DBACKEND_OPENCILK -fopencilk $(BENCH_SRC) -o $@ $(MATIO_LIBS) -lm
clean:
	rm -rf build results/*.csv
