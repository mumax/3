#include <stdint.h>
#include "float3.h"

// Per-cell parameter: constant (arr == NULL) or per-cell array.
static __device__ inline float pc_par(float* __restrict__ arr, float mul, int i) {
    return (arr == NULL) ? mul : mul * arr[i];
}

// Adds the anisotropy stiffness scale [Tesla] to d. This is the *anisotropy-field scale*,
// i.e. the largest |curvature| of the energy on the unit sphere (tangent directions,
// including the m.B constraint shift) at the high-symmetry directions, divided by Ms.
// It does not depend on m, so it can be built once.
//
//   uniaxial  E = -Ku1 (u.m)^2 - Ku2 (u.m)^4          : (2|Ku1| + 4|Ku2|) / Ms        (at the axis)
//   cubic     E = Kc1 S + Kc2 a^2b^2c^2 + Kc3 S^2,
//             S = a^2b^2 + b^2c^2 + a^2c^2            : (2|Kc1| + 4/9|Kc2| + 8/9|Kc3|) / Ms
//                                                       (Kc1 at <100>, Kc2 and Kc3 at <111>)
//
// This is a heuristic scalar estimate (the true Hessian is rank-1/indefinite), summed
// over terms like an upper estimate.
extern "C" __global__ void
addprecondanis(float* __restrict__ d,
               float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
               float* __restrict__ Ms_, float Ms_mul,
               float* __restrict__ Ku1_, float Ku1_mul,
               float* __restrict__ Ku2_, float Ku2_mul,
               float* __restrict__ Kc1_, float Kc1_mul,
               float* __restrict__ Kc2_, float Kc2_mul,
               float* __restrict__ Kc3_, float Kc3_mul,
               int N) {

    int i =  ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    if (i < N) {
        float3 m0 = make_float3(mx[i], my[i], mz[i]);
        if (is0(m0)) {
            return;
        }
        float ms = pc_par(Ms_, Ms_mul, i);
        if (ms == 0.0f) {
            return;
        }

        float k = 2.0f * fabsf(pc_par(Ku1_, Ku1_mul, i))
                + 4.0f * fabsf(pc_par(Ku2_, Ku2_mul, i))
                + 2.0f * fabsf(pc_par(Kc1_, Kc1_mul, i))
                + (4.0f/9.0f) * fabsf(pc_par(Kc2_, Kc2_mul, i))
                + (8.0f/9.0f) * fabsf(pc_par(Kc3_, Kc3_mul, i));

        d[i] += k / ms;
    }
}
