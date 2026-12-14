#include <stdint.h>

// dst = |Ms| * src, with Ms a per-cell value (constant if Ms_ == NULL), applied to all 3 components.
// Used to form Ms-weighted dot products for the Barzilai-Borwein step size. dst must not alias src.
extern "C" __global__ void
precondmsmul(float* __restrict__ dstx, float* __restrict__ dsty, float* __restrict__ dstz,
             float* __restrict__ srcx, float* __restrict__ srcy, float* __restrict__ srcz,
             float* __restrict__ Ms_, float Ms_mul, int N) {

    int i =  ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    if (i < N) {
        float ms = (Ms_ == NULL) ? Ms_mul : Ms_mul * Ms_[i];
        ms = fabsf(ms);
        dstx[i] = ms * srcx[i];
        dsty[i] = ms * srcy[i];
        dstz[i] = ms * srcz[i];
    }
}
