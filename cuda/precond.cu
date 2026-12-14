#include <stdint.h>

// dst = w * src, with a per-cell scalar w applied to all 3 components.
// Used for: preconditioned torque (P t), and the weighted BB dot products
// (P^-1 s and P y). dst must not alias src (__restrict__).
extern "C" __global__ void
scalevec(float* __restrict__ dstx, float* __restrict__ dsty, float* __restrict__ dstz,
         float* __restrict__ srcx, float* __restrict__ srcy, float* __restrict__ srcz,
         float* __restrict__ w, int N) {

    int i =  ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    if (i < N) {
        float wi = w[i];
        dstx[i] = wi * srcx[i];
        dsty[i] = wi * srcy[i];
        dstz[i] = wi * srcz[i];
    }
}
