# MPI halo exchange for 2D heat diffusion

A C11 Jacobi solver compares blocking row exchange with nonblocking communication overlapped with interior updates. Both modes check every grid point against a discrete reference. The shared stencil reached a **maximum absolute error of `1.22e-14`** after 1,000 steps in a serial 65 × 65 plate test.

![Normalized center temperature on a 65 by 65 plate falls from 1.000 at step zero to 0.618 at step 500 and 0.381 at step 1000](docs/plate.png)

[Stencil](src/stencil.h) · [MPI exchange](src/heat_mpi.c) · [Plate results](docs/plate.csv) · [Regression tests](tests/plate.c) · [MPI CI](.github/workflows/ci.yml) · [Build and run](#build-and-run)

## Pointwise verification

The initial field is `sin(πi/(n−1)) sin(πj/(n−1))`. A five-point stencil multiplies each interior value by `1 − 8α sin²(π/(2(n−1)))` per step. This discrete solution checks the selected eigenmode and fixed boundaries. Other initial fields require a different reference.

All four edges now stay at ambient temperature and timing repetitions restart from the same initial field. Earlier runs updated the top and bottom edges and reused the previous final state. The [archived results](#archived-single-node-results) retain those original conditions.

`MPI_Allreduce` collects the maximum absolute error across ranks. Nonfinite values or errors above `1e-10` stop the run before it prints a timing row. The serial regression injects a NaN and a pair of errors of +0.01 and −0.01. The pair preserves the checksum but fails the pointwise check.

The image uses normalized temperature above ambient and counts discrete steps. It has no calibration to a specific material. Recreate it without MPI.

```bash
make plate-test
./build/plate build/fields.csv               # Export the three snapshots
python scripts/plot_plate.py                 # NumPy and Matplotlib
```

## Domain decomposition

- 5-point explicit Jacobi stencil (`alpha = 0.20`, below the 0.25 2D stability limit) on an `n × n` grid
- 1D contiguous row-band decomposition with two halo rows per rank
- Two halo modes (`-m sendrecv` default vs `-m isend` overlapping interior `2..local-1` rows with `MPI_Isend/Irecv`)
- `MPI_PROC_NULL` boundaries so edge ranks need no special-case branches
- CI compares the checksum printed to six decimal places across `1/2/4` ranks and both halo modes, in addition to the pointwise check.

## Build and run

```bash
make build                       # mpicc -O3 -march=native
mpirun -np 4 ./build/heat_mpi -n 256 -t 51 -r 3 -m isend
mpirun -np 4 ./build/heat_mpi -n 1024 -t 200 -r 3
mpirun -np 4 ./build/heat_mpi -n 1024 -t 200 -r 3 -m isend
make bench                       # strong + fixed rows per rank -> results/*.csv
```

## Archived single-node results

![Strong scaling before the fixed-edge change](docs/scaling.svg)

The archived checksums cover five consecutive 100-step runs, so they differ from a single corrected 100-step result. Repeat the measurements on the target machine before selecting an exchange mode.

These runs used WSL2 Ubuntu 24.04, an Intel Core i7-14650HX (12 visible threads), GCC 16.2.0 and Open MPI 5.0.11. Each row reports the median of 3–5 runs after an untimed warmup exchange.

### 1. Strong scaling on `1024²` (8 MiB/array) vs `2048²` (32 MiB/array)

| ranks | `1024²` ms/step | `1024²` MLUPS | `1024²` speedup | `2048²` ms/step | `2048²` MLUPS | `2048²` speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.326 | 3,212 | 1.00× | 3.501 | 1,198 | 1.00× |
| 2 | 0.173 | 6,063 | 1.89× | 2.015 | 2,081 | 1.74× |
| 4 | 0.103 | 10,216 | 3.18× | 1.346 | 3,116 | 2.60× |
| 8 | 0.051 | 20,652 | **6.43× (80%)** | 1.077 | 3,894 | **3.25× (41%)** |

### 2. Fixed rows per rank, 512 rows (`n = 512, 1024, 2048, 4096`)

| ranks | n | ms/step | MLUPS |
| --- | --- | --- | --- |
| 1 | 512 | 0.088 | 2,983 |
| 2 | 1,024 | 0.217 | 4,827 |
| 4 | 2,048 | 1.243 | 3,374 |
| 8 | 4,096 | 5.445 | 3,081 |

### 3. Blocking and nonblocking exchange on one node

Each measurement used eight ranks and 100 steps. The table reports the median of five runs.

| grid | `sendrecv` ms/step (MLUPS) | `isend` overlap ms/step (MLUPS) | checksum (both identical) |
| --- | --- | --- | --- |
| `1024²` | **0.050** (21,127) | 0.110 (9,553) | `423385.423089` |
| `2048²` | **0.962** (4,359) | 1.305 (3,214) | `1697470.422029` |
| `4096²` | **5.757** (2,914) | 6.730 (2,493) | `6795472.397001` |

## Interpreting the archived runs

- Eight ranks delivered 6.43× speedup at 1,024² and 3.25× at 2,048². The larger working set may increase memory pressure. This run recorded no cache-miss or bandwidth counters.
- Fixed rows per rank also increase the width of each row. At eight ranks, every rank handles eight times as many cells as at one rank. The driver calls this mode `fixed_rows` and uses 128 rows by default. Reproduce the table's grid sizes with `-w 512`.
- Non-blocking exchange took 17% to 120% longer than Sendrecv for these three single-node workloads. Actual progress and overlap depend on the MPI implementation and topology. Multi-node performance remains unmeasured.

## License

MIT
