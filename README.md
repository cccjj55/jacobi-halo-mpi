# MPI 热扩散 · 怎样发现总和没变的温度场错误？

把一块薄板的四条边固定在环境温度，观察中心热点消散。在并行求解中，如果两个网格点的误差恰好一正一负，全场温度之和仍然正确。我用一个有离散解析解的初始温度场，给两种 MPI 通信方式加上逐点检查。

[查看数值核](src/stencil.h) · [对照两种通信实现](src/heat_mpi.c) · [看算例输出](docs/plate.csv) · [复现反例](tests/plate.c)

![65×65 薄板的归一化温差场。第 0、500、1000 步的中心温差依次为 1.000、0.618、0.381。](docs/plate.png)

**我修复了两个会影响复现的问题**　旧循环更新了应固定的上下边界，重复计时也会接着上一轮的终态往下算。现在四边保持零温差，每轮从同一初值启动，最后用 `MPI_Allreduce` 汇总全场最大绝对误差。出现非有限数或误差超过 `1e-10` 时退出，不输出计时行。

**验证范围**　图中 65 × 65 案例在本地串行运行与 MPI 共用的 C11 数值核。第 1,000 步最大绝对误差为 `1.22e-14`。测试还注入了一对 ±0.01 的抵消误差和一个 NaN。图中的时间单位是离散步，温差经过归一化，未标定真实材料。多进程验证见 [CI](.github/workflows/ci.yml)。

```bash
make plate-test                              # 无需 MPI
./build/plate build/fields.csv               # 导出三帧场数据
python scripts/plot_plate.py                 # NumPy + Matplotlib
make build                                   # mpicc
mpirun -np 4 ./build/heat_mpi -n 256 -t 51 -r 3 -m isend
```

For the initial field `sin(πi/(n−1)) sin(πj/(n−1))`, the five-point stencil multiplies each interior value by `1 − 8α sin²(π/(2(n−1)))` at each step. This exact discrete reference checks the selected eigenmode and boundary treatment. Other initial conditions need a different reference.

## The kernel

- 5-point explicit Jacobi stencil (`alpha = 0.20`, below the 0.25 2D stability limit) on an `n × n` grid
- 1D contiguous row-band decomposition with two halo rows per rank
- Two halo modes (`-m sendrecv` default vs `-m isend` overlapping interior `2..local-1` rows with `MPI_Isend/Irecv`)
- `MPI_PROC_NULL` boundaries so edge ranks need no special-case branches
- CI compares the checksum printed to six decimal places across `1/2/4` ranks and both halo modes, in addition to the pointwise check.

## Build and run

```bash
make build                       # mpicc -O3 -march=native
mpirun -np 4 ./build/heat_mpi -n 1024 -t 200 -r 3
mpirun -np 4 ./build/heat_mpi -n 1024 -t 200 -r 3 -m isend
make bench                       # strong + fixed rows per rank -> results/*.csv
```

## Archived single-node results

![Strong scaling before the fixed-edge change](docs/scaling.svg)

These timings predate the boundary and repetition fixes. They illustrate the performance experiment. Re-run on your target machine before making a scheduling decision. The old checksums below refer to five consecutive 100-step runs, so they differ from the corrected 100-step result.


Machine: WSL2 Ubuntu 24.04, `Intel Core i7-14650HX` (12 visible threads), gcc 16.2.0 + OpenMPI 5.0.11.
Median of 3–5 timed runs after an untimed warmup exchange.

### 1. Strong scaling: `1024²` (8 MiB/array) vs `2048²` (32 MiB/array)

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

### 3. Does `MPI_Isend/Irecv` overlap help on a single node? (8 ranks, 100 steps, median of 5)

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
