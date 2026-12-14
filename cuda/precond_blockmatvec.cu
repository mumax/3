#include <stdint.h>
#include "exchange.h"
#include "float3.h"

static __device__ inline float pc_par(float* __restrict__ arr, float mul, int i) {
    return (arr == NULL) ? mul : mul * arr[i];
}

static __device__ inline bool pc_active(float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                                        float* __restrict__ Ms_, float Ms_mul, int I) {
    float3 m = make_float3(mx[I], my[I], mz[I]);
    return !is0(m) && pc_par(Ms_, Ms_mul, I) > 0.0f;
}

// Block-Jacobi preconditioner, inverse:  dst = (1/pscale) * K_b src   (needed for the BB1 step)
//   (K_b s)_i = d_i (1+shift) s_i - (1/Ms_i) * sum_{j in same tile, non-empty} w_dir A_ij s_j
// This is the exact inverse of precondblocksolve (same tiles, same neighbour rules), but needs
// no stored matrix: it is a stencil restricted to the tile.
extern "C" __global__ void
precondblockmatvec(float* __restrict__ dstx, float* __restrict__ dsty, float* __restrict__ dstz,
                   float* __restrict__ srcx, float* __restrict__ srcy, float* __restrict__ srcz,
                   float* __restrict__ d,
                   float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                   float* __restrict__ Ms_, float Ms_mul,
                   float* __restrict__ aLUT2d, uint8_t* __restrict__ regions,
                   float wx, float wy, float wz, float invscale, float shift,
                   float kx, float ky, float kz,
                   int Nx, int Ny, int Nz, int tx, int ty, int tz,
                   int ox, int oy, int oz) {

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;
    if (ix >= Nx || iy >= Ny || iz >= Nz) {
        return;
    }

    int I = (iz * Ny + iy) * Nx + ix;
    float3 s0 = make_float3(srcx[I], srcy[I], srcz[I]);

    if (!pc_active(mx, my, mz, Ms_, Ms_mul, I)) {
        // inactive cells are decoupled identity rows: exact inverse of the scaling in precondblocksolve
        dstx[I] = s0.x * invscale;
        dsty[I] = s0.y * invscale;
        dstz[I] = s0.z * invscale;
        return;
    }

    float ms = pc_par(Ms_, Ms_mul, I);
    uint8_t r0 = regions[I];
    int lx = (ix + ox) % tx;   // position inside the (shifted) tile
    int ly = (iy + oy) % ty;
    int lz = (iz + oz) % tz;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);

#define PC_NB(COND, J, WW)                                                   \
    if (COND) {                                                              \
        if (pc_active(mx, my, mz, Ms_, Ms_mul, (J))) {                       \
            float a_ = (WW) * aLUT2d[symidx(r0, regions[(J)])];              \
            sum.x += a_ * srcx[(J)];                                         \
            sum.y += a_ * srcy[(J)];                                         \
            sum.z += a_ * srcz[(J)];                                         \
        }                                                                    \
    }

    PC_NB(lx > 0 && ix > 0,                         I - 1,       wx)
    PC_NB(lx < tx - 1 && ix + 1 < Nx,     I + 1,       wx)
    PC_NB(ly > 0 && iy > 0,                         I - Nx,      wy)
    PC_NB(ly < ty - 1 && iy + 1 < Ny,     I + Nx,      wy)
    PC_NB(lz > 0 && iz > 0,                         I - Nx * Ny, wz)
    PC_NB(lz < tz - 1 && iz + 1 < Nz,     I + Nx * Ny, wz)

    float sh = 1.0f + shift;
    float inv_ms = 1.0f / ms;
    dstx[I] = ((d[I] + kx * ms) * sh * s0.x - inv_ms * sum.x) * invscale;
    dsty[I] = ((d[I] + ky * ms) * sh * s0.y - inv_ms * sum.y) * invscale;
    dstz[I] = ((d[I] + kz * ms) * sh * s0.z - inv_ms * sum.z) * invscale;
}
