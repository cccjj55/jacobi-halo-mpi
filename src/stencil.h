#pragma once
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define ALPHA 0.20 /* diffusion number, must stay below 0.25 for 2D explicit */

static void init_field(double *u, int local_rows, int n, int rank) {
    /* u[i][j] with i in [0, local_rows+2), j in [0, n) */
    const int stride = n;
    for (int i = 0; i < local_rows + 2; ++i) {
        const int gi = rank * local_rows + (i - 1); /* global row index, halos included */
        for (int j = 0; j < n; ++j) {
            double v = 0.0;
            if (gi > 0 && gi < n - 1 && j > 0 && j < n - 1) {
                const double x = (double)gi / (double)(n - 1);
                const double y = (double)j / (double)(n - 1);
                v = sin(M_PI * x) * sin(M_PI * y);
            }
            u[i * stride + j] = v;
        }
    }
}

static void step_range(double *u, double *unew, int r_begin, int r_end, int n, int first_global) {
    const int stride = n;
    for (int i = r_begin; i <= r_end; ++i) {
        /* Both buffers start at zero on the four physical edges. */
        const int gi = first_global + i - 1;
        if (gi == 0 || gi == n - 1) continue;
        for (int j = 1; j < n - 1; ++j) {
            unew[i * stride + j] = u[i * stride + j] +
                                   ALPHA * (u[(i - 1) * stride + j] + u[(i + 1) * stride + j] +
                                            u[i * stride + j - 1] + u[i * stride + j + 1] -
                                            4.0 * u[i * stride + j]);
        }
        unew[i * stride + 0] = 0.0;
        unew[i * stride + (n - 1)] = 0.0;
    }
}

static double mode_error(const double *u, double *scratch, int local_rows, int n, int rank, int steps) {
    const int stride = n;
    init_field(scratch, local_rows, n, rank);
    double half_sine = sin(M_PI / (2.0 * (n - 1)));
    double decay = pow(1.0 - 8.0 * ALPHA * half_sine * half_sine, steps);
    double local_err = 0.0;
    for (int i = 1; i <= local_rows; ++i) {
        for (int j = 0; j < n; ++j) {
            const int k = i * stride + j;
            const double err = fabs(u[k] - decay * scratch[k]);
            local_err = isfinite(err) ? fmax(local_err, err) : INFINITY;
        }
    }
    return local_err;
}
