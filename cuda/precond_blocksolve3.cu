#include <stdint.h>
#include "float3.h"

static __device__ inline float pc_par(float* __restrict__ arr, float mul, int i) {
    return (arr == NULL) ? mul : mul * arr[i];
}

static __device__ inline bool pc_active(float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                                        float* __restrict__ Ms_, float Ms_mul, int I) {
    float3 m = make_float3(mx[I], my[I], mz[I]);
    return !is0(m) && pc_par(Ms_, Ms_mul, I) > 0.0f;
}

static __device__ inline int pc_ext(int axis, int tx, int ty, int tz) {
    return (axis == 0) ? tx : ((axis == 1) ? ty : tz);
}

// see precond_blockfactor.cu
static __device__ inline void pc_decode(int i, int tx, int ty, int tz, int perm, int* lx, int* ly, int* lz) {
    int p0 = perm & 3;
    int p1 = (perm >> 2) & 3;
    int e0 = pc_ext(p0, tx, ty, tz);
    int e1 = pc_ext(p1, tx, ty, tz);
    int c0 = i % e0;
    int c1 = (i / e0) % e1;
    int c2 = i / (e0 * e1);
    *lx = (p0 == 0) ? c0 : ((p1 == 0) ? c1 : c2);
    *ly = (p0 == 1) ? c0 : ((p1 == 1) ? c1 : c2);
    *lz = (p0 == 2) ? c0 : ((p1 == 2) ? c1 : c2);
}

// Block-Jacobi preconditioner, apply, for the per-component (tensor) variant:
//   dst_c = pscale * K_b,c^-1 src_c      for c = x, y, z, each with its OWN factorization.
// (precondblockfactor was run with ncf=3: factor index = 3*tile + c.)
// ONE WARP PER (TILE, COMPONENT) (launch with 32*3*T threads), scalar right-hand side.
// X is scratch space of 3*n floats per tile. The result is NOT projected perpendicular to m
// (the components are solved by different warps); call precondtangent afterwards.
extern "C" __global__ void
precondblocksolve3(float* __restrict__ dstx, float* __restrict__ dsty, float* __restrict__ dstz,
                   float* __restrict__ srcx, float* __restrict__ srcy, float* __restrict__ srcz,
                   float* __restrict__ L,
                   float* X,
                   float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                   float* __restrict__ Ms_, float Ms_mul,
                   float pscale,
                   int Nx, int Ny, int Nz,
                   int tx, int ty, int tz, int perm, int bw,
                   int nTx, int nTy, int nTz,
                   int ox, int oy, int oz) {

    int gtid = ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    int gwarp = gtid >> 5;
    int lane = gtid & 31;
    int T = nTx * nTy * nTz;
    if (gwarp >= 3 * T) {
        return; // whole warp
    }
    int tile = gwarp / 3;
    int comp = gwarp % 3;

    int tix = tile % nTx;
    int tiy = (tile / nTx) % nTy;
    int tiz = tile / (nTx * nTy);
    int x0 = tix * tx - ox;   // tile origin, shifted by (ox,oy,oz): cells outside the grid are padding
    int y0 = tiy * ty - oy;
    int z0 = tiz * tz - oz;
    int n = tx * ty * tz;
    int W = bw + 1;

    const float* A = L + (size_t)gwarp * (size_t)n * (size_t)W;
    float* x = X + (size_t)gwarp * (size_t)n;
    float* src = (comp == 0) ? srcx : ((comp == 1) ? srcy : srcz);
    float* dst = (comp == 0) ? dstx : ((comp == 1) ? dsty : dstz);

    // gather: r = Ms^1/2 * src_c
    for (int i = lane; i < n; i += 32) {
        int lx, ly, lz;
        pc_decode(i, tx, ty, tz, perm, &lx, &ly, &lz);
        int gx = x0 + lx;
        int gy = y0 + ly;
        int gz = z0 + lz;

        float r = 0.0f;
        if (gx >= 0 && gy >= 0 && gz >= 0 && gx < Nx && gy < Ny && gz < Nz) {
            int I = (gz * Ny + gy) * Nx + gx;
            r = src[I];
            if (pc_active(mx, my, mz, Ms_, Ms_mul, I)) {
                r *= sqrtf(pc_par(Ms_, Ms_mul, I));
            }
        }
        x[i] = r;
    }
    __syncwarp();

    // forward substitution: L y = r
    for (int i = 0; i < n; i++) {
        float s = 0.0f;
        for (int p = max(0, i - bw) + lane; p < i; p += 32) {
            s += A[i * W + (bw - (i - p))] * x[p];
        }
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffff, s, off);
        }
        if (lane == 0) {
            x[i] = (x[i] - s) * A[i * W + bw]; // stored 1/L_ii
        }
        __syncwarp();
    }

    // backward substitution: L^T x = y (column oriented)
    for (int i = n - 1; i >= 0; i--) {
        float v = x[i] * A[i * W + bw];
        __syncwarp(); // everybody has read y_i before it is overwritten
        for (int p = max(0, i - bw) + lane; p < i; p += 32) {
            x[p] -= A[i * W + (bw - (i - p))] * v;
        }
        if (lane == 0) {
            x[i] = v;
        }
        __syncwarp();
    }

    // scatter: dst_c = pscale * Ms^-1/2 * x
    for (int i = lane; i < n; i += 32) {
        int lx, ly, lz;
        pc_decode(i, tx, ty, tz, perm, &lx, &ly, &lz);
        int gx = x0 + lx;
        int gy = y0 + ly;
        int gz = z0 + lz;
        if (gx >= 0 && gy >= 0 && gz >= 0 && gx < Nx && gy < Ny && gz < Nz) {
            int I = (gz * Ny + gy) * Nx + gx;
            float f = pscale;
            if (pc_active(mx, my, mz, Ms_, Ms_mul, I)) {
                f = pscale / sqrtf(pc_par(Ms_, Ms_mul, I));
            }
            dst[I] = x[i] * f;
        }
    }
}
