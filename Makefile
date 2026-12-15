MPICC ?= mpicc
CFLAGS ?= -O3 -march=native -Wall -Wextra -std=c11
LDFLAGS ?= -lm
NP_LIST ?= 1 2 4 8

BIN := build/heat_mpi

.PHONY: all build bench clean plate-test

all: build

build: $(BIN)

$(BIN): src/heat_mpi.c src/stencil.h
	@mkdir -p build results
	$(MPICC) $(CFLAGS) $< -o $(BIN) $(LDFLAGS)

plate-test: tests/plate.c src/stencil.h
	@mkdir -p build
	$(CC) $(CFLAGS) $< -o build/plate $(LDFLAGS)
	./build/plate

bench: build
	NP_LIST="$(NP_LIST)" bash scripts/scaling.sh

clean:
	rm -rf build results
