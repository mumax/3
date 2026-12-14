#include <stdint.h>

// Turns the accumulated stiffness d into the preconditioner P = dmin/d and its inverse
// P^-1 = d/dmin, where dmin is the smallest positive stiffness (so P <= 1).
// Cells with d <= 0 (empty cells, or cells with no stiffness at all) get the neutral P = 1.
extern "C" __global__ void
precondfinalize(float* __restrict__ p, float* __restrict__ pinv,
                float* __restrict__ d, float dmin, int N) {

    int i =  ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    if (i < N) {
        float di = d[i];
        if (di > 0.0f) {
            p[i]    = dmin / di;
            pinv[i] = di / dmin;
        } else {
            p[i]    = 1.0f;
            pinv[i] = 1.0f;
        }
    }
}
