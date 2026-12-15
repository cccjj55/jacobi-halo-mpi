/* Serial verification of the same stencil used by both MPI paths. */
#include "../src/stencil.h"
#include <stdio.h>

enum { N = 65, LEN = (N + 2) * N };
static double a[LEN], b[LEN], scratch[LEN];

int main(int argc, char **argv) {
    double *u = a, *next = b;
    init_field(u, N, N, 0);
    const int center = (N/2 + 1) * N + N/2;
    FILE *fields = argc > 1 ? fopen(argv[1], "w") : NULL;
    if (argc > 1 && !fields) return 4;
    puts("step,center_excess,max_abs_error");
    for (int t = 0; t <= 1000; ++t) {
        if (fields && t % 500 == 0) {
            for (int i = 1; i <= N; ++i) {
                for (int j = 0; j < N; ++j)
                    fprintf(fields, "%.9f%c", u[i*N + j], j == N - 1 ? '\n' : ',');
            }
        }
        if (t % 100 == 0 || t == 1) {
            const double err = mode_error(u, scratch, N, N, 0, t);
            if (err > 1e-10) return 1;
            printf("%d,%.9f,%.9e\n", t, u[center], err);
        }
        if (t == 1000) break;
        step_range(u, next, 1, N, N, 0);
        double *tmp = u;
        u = next;
        next = tmp;
    }
    if (fields && fclose(fields) != 0) return 5;
    /* A checksum alone cannot distinguish these equal and opposite errors. */
    u[center] += 0.01;
    u[center + 1] -= 0.01;
    if (mode_error(u, scratch, N, N, 0, 1000) < 0.009) return 2;
    u[center] = NAN;
    return isfinite(mode_error(u, scratch, N, N, 0, 1000)) ? 3 : 0;
}
