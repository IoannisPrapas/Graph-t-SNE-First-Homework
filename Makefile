# Homework 1 development build.
#
# Examples:
#   make test BACKEND=seq
#   make test BACKEND=pthreads THREADS=4
#   make test BACKEND=openmp THREADS=4
#   make test BACKEND=opencilk
#
# The full hw1 executable will be added as the remaining kernels are
# implemented. All commands are intended to run inside Ubuntu/WSL.

CC ?= gcc
BACKEND ?= seq
THREADS ?= 1

CPPFLAGS += -Isrc -Istarter
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
LDLIBS += -lm

ifeq ($(BACKEND),pthreads)
  CPPFLAGS += -DHW_BACKEND=1
  CFLAGS += -pthread
  LDLIBS += -pthread
else ifeq ($(BACKEND),openmp)
  CPPFLAGS += -DHW_BACKEND=2
  CFLAGS += -fopenmp
  LDLIBS += -fopenmp
else ifeq ($(BACKEND),opencilk)
  CC := /opt/opencilk-3.0.0/bin/clang
  CPPFLAGS += -DHW_BACKEND=3
  CFLAGS += -fopencilk
  LDLIBS += -fopencilk
else
  CPPFLAGS += -DHW_BACKEND=0
endif

TEST_SOURCES = tests/test_probabilities.c src/parallel.c \
               src/probability.c src/attraction.c

.PHONY: all test clean
all: test

tests/test_probabilities: $(TEST_SOURCES) src/parallel.h \
                          src/probability.h src/attraction.h starter/data.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(TEST_SOURCES) $(LDLIBS)

test: tests/test_probabilities
	./tests/test_probabilities

clean:
	rm -f tests/test_probabilities
