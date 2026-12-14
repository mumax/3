#include <stdint.h>
#include "float3.h"

// Adds the self-term stiffness of the demagnetizing field to d [Tesla]:
//
//     d_i += c * Ms_i,   with c = mu0 * trace(N_self)/3 = mu0/3
//
// The self demag tensor of a rectangular cell has trace 1 for any cell shape, so its
// average eigenvalue is 1/3. (Per-component N_xx(0), N_yy(0), N_zz(0) would differ for
// non-cubic cells; we collapse to a scalar because the preconditioner is scalar.)
extern "C" __global__ void
addpreconddemag(float* __restrict__ d,
                float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                float* __restrict__ Ms_, float Ms_mul, float c, int N) {

    int i =  ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    if (i < N) {
        float3 m0 = make_float3(mx[i], my[i], mz[i]);
        if (is0(m0)) {
            return;
        }
        float ms = (Ms_ == NULL) ? Ms_mul : Ms_mul * Ms_[i];
        d[i] += c * ms;
    }
}
