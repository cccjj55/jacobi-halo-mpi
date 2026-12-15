/* 2D heat conduction, explicit Jacobi, 1D row decomposition with MPI.
 *
 * The measurement is the loop, not the setup: timing starts after the halo
 * exchange pattern has run once, so the first (cold) exchange is not in the sample.
 *
 * Domain: N x N global grid, rank r owns a contiguous band of rows.
 * Each rank keeps a (local + 2) x N buffer: two halo rows plus its own band.
 */
#include <math.h>
#include <limits.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "stencil.h"

static void exchange_halos(double *u, int local_rows, int n, int rank, int size, MPI_Comm comm) {
    const int stride = n;
    MPI_Status status;
    const int up = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    const int down = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    /* send my first row up, receive the row below into the bottom halo */
    MPI_Sendrecv(&u[1 * stride], n, MPI_DOUBLE, up, 0, &u[(local_rows + 1) * stride], n, MPI_DOUBLE,
                 down, 0, comm, &status);

    /* send my last row down, receive from above into the top halo */
    MPI_Sendrecv(&u[local_rows * stride], n, MPI_DOUBLE, down, 1, &u[0 * stride], n, MPI_DOUBLE, up,
                 1, comm, &status);
}

static void step_isend_overlap(double *u, double *unew, int local_rows, int n, int rank, int size,
                               MPI_Comm comm) {
    const int stride = n;
    const int up = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    const int down = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;
    MPI_Request reqs[4];

    MPI_Irecv(&u[(local_rows + 1) * stride], n, MPI_DOUBLE, down, 0, comm, &reqs[0]);
    MPI_Irecv(&u[0 * stride], n, MPI_DOUBLE, up, 1, comm, &reqs[1]);
    MPI_Isend(&u[1 * stride], n, MPI_DOUBLE, up, 0, comm, &reqs[2]);
    MPI_Isend(&u[local_rows * stride], n, MPI_DOUBLE, down, 1, comm, &reqs[3]);

    if (local_rows > 2) {
        step_range(u, unew, 2, local_rows - 1, n, rank * local_rows);
    }

    MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);
    step_range(u, unew, 1, 1, n, rank * local_rows);
    if (local_rows > 1) {
        step_range(u, unew, local_rows, local_rows, n, rank * local_rows);
    }
}

int main(int argc, char **argv) {
    int n = 1024, steps = 100, reps = 3, rows_per_rank = 0, use_isend = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) rows_per_rank = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) use_isend = !strcmp(argv[++i], "isend");
    }

    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rows_per_rank > 0)
        n = rows_per_rank <= INT_MAX / size ? rows_per_rank * size : 0;
    if (n < 3 || steps <= 0 || (long long)n * (n / size + 2LL) > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Invalid grid or step count\n");
        MPI_Finalize();
        return 2;
    }

    if (n % size != 0) {
        if (rank == 0) fprintf(stderr, "n (%d) must be divisible by ranks (%d)\n", n, size);
        MPI_Finalize();
        return 2;
    }

    const int local_rows = n / size;
    const int stride = n;
    double *u = calloc((size_t)(local_rows + 2) * stride, sizeof(double));
    double *unew = calloc((size_t)(local_rows + 2) * stride, sizeof(double));
    if (!u || !unew) {
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    init_field(u, local_rows, n, rank);
    memcpy(unew, u, (size_t)(local_rows + 2) * stride * sizeof(double));

    /* warm the exchange path once, untimed */
    exchange_halos(u, local_rows, n, rank, size, MPI_COMM_WORLD);

    double median = 0.0;
    double samples[16];
    if (reps < 1) reps = 1;
    if (reps > 16) reps = 16;

    for (int r = 0; r < reps; ++r) {
        /* Repetitions must start at the same physical time. */
        if (r) init_field(u, local_rows, n, rank);
        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();
        for (int s = 0; s < steps; ++s) {
            if (use_isend) {
                step_isend_overlap(u, unew, local_rows, n, rank, size, MPI_COMM_WORLD);
            } else {
                exchange_halos(u, local_rows, n, rank, size, MPI_COMM_WORLD);
                step_range(u, unew, 1, local_rows, n, rank * local_rows);
            }
            double *tmp = u;
            u = unew;
            unew = tmp;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        const double dt = MPI_Wtime() - t0;
        samples[r] = dt;
    }

    /* median of the samples */
    for (int a = 1; a < reps; ++a) {
        double key = samples[a];
        int b = a - 1;
        while (b >= 0 && samples[b] > key) {
            samples[b + 1] = samples[b];
            --b;
        }
        samples[b + 1] = key;
    }
    median = (samples[(reps - 1) / 2] + samples[reps / 2]) * 0.5;

    /* The initial field is an eigenmode of the discrete Dirichlet stencil.
       Check every owned cell outside timing, including rank and domain edges. */
    const double local_err = mode_error(u, unew, local_rows, n, rank, steps);
    double max_err;
    MPI_Allreduce(&local_err, &max_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0) fprintf(stderr, "max_abs_error=%.9e\n", max_err);
    if (max_err > 1e-10) {
        free(u);
        free(unew);
        MPI_Finalize();
        return 4;
    }

    /* deterministic checksum so different rank counts can be compared */
    double local_sum = 0.0;
    for (int i = 1; i <= local_rows; ++i)
        for (int j = 0; j < n; ++j) local_sum += u[i * stride + j];
    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const double updates = (double)n * (double)n * (double)steps;
        printf("%s,%d,%d,%d,%.6f,%.3f,%.2f,%.6f\n", rows_per_rank > 0 ? "fixed_rows" : "strong", n, steps,
               size, median, median / steps * 1e3, updates / median / 1e6, global_sum);
        fflush(stdout);
    }

    free(u);
    free(unew);
    MPI_Finalize();
    return 0;
}
