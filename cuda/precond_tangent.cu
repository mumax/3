#include <stdint.h>
#include "float3.h"

// v -= (v.m) m for every non-empty cell: projects a vector field perpendicular to m, in place.
// Needed after precondblocksolve3, which solves the three components independently.
extern "C" __global__ void
precondtangent(float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
               float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz, int N) {

    int i =  ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    if (i < N) {
        float3 m = make_float3(mx[i], my[i], mz[i]);
        if (is0(m)) {
            return;
        }
        float dp = vx[i] * m.x + vy[i] * m.y + vz[i] * m.z;
        vx[i] -= dp * m.x;
        vy[i] -= dp * m.y;
        vz[i] -= dp * m.z;
    }
}
