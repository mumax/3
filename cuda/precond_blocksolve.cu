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

// Block-Jacobi preconditioner, apply:  dst = pscale * K_b^-1 src,  K_b = Ms^-1/2 S Ms^1/2
// i.e. dst = pscale * Ms^-1/2 S^-1 Ms^1/2 src, per tile, using the factors from precondblockfactor.
// ONE WARP PER TILE (launch with 32*T threads); all 3 components are solved together.
// X is scratch space of 3*n floats per tile. If project != 0 the result is projected
// perpendicular to m (keeps the Cayley step norm-preserving).
//
// Forward substitution is row oriented (a dot product over the band, reduced over the warp),
// backward substitution is column oriented (lanes update disjoint entries, no reduction).
// Both only read rows of L, which are contiguous in memory.
extern "C" __global__ void
precondblocksolve(float* __restrict__ dstx, float* __restrict__ dsty, float* __restrict__ dstz,
                  float* __restrict__ srcx, float* __restrict__ srcy, float* __restrict__ srcz,
                  float* __restrict__ L,
                  float* X,
                  float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                  float* __restrict__ Ms_, float Ms_mul,
                  float pscale, int project,
                  int Nx, int Ny, int Nz,
                  int tx, int ty, int tz, int perm, int bw,
                  int nTx, int nTy, int nTz,
                  int ox, int oy, int oz) {

    int gtid = ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    int tile = gtid >> 5;
    int lane = gtid & 31;
    int T = nTx * nTy * nTz;
    if (tile >= T) {
        return; // whole warp
    }

    int tix = tile % nTx;
    int tiy = (tile / nTx) % nTy;
    int tiz = tile / (nTx * nTy);
    int x0 = tix * tx - ox;   // tile origin, shifted by (ox,oy,oz): cells outside the grid are padding
    int y0 = tiy * ty - oy;
    int z0 = tiz * tz - oz;
    int n = tx * ty * tz;
    int W = bw + 1;

    const float* A = L + (size_t)tile * (size_t)n * (size_t)W;
    float* xa = X + (size_t)tile * (size_t)(3 * n);
    float* xb = xa + n;
    float* xc = xb + n;

    // gather: r = Ms^1/2 * src
    for (int i = lane; i < n; i += 32) {
        int lx, ly, lz;
        pc_decode(i, tx, ty, tz, perm, &lx, &ly, &lz);
        int gx = x0 + lx;
        int gy = y0 + ly;
        int gz = z0 + lz;

        float3 r = make_float3(0.0f, 0.0f, 0.0f);
        if (gx >= 0 && gy >= 0 && gz >= 0 && gx < Nx && gy < Ny && gz < Nz) {
            int I = (gz * Ny + gy) * Nx + gx;
            r = make_float3(srcx[I], srcy[I], srcz[I]);
            if (pc_active(mx, my, mz, Ms_, Ms_mul, I)) {
                float sc = sqrtf(pc_par(Ms_, Ms_mul, I));
                r.x *= sc;
                r.y *= sc;
                r.z *= sc;
            }
        }
        xa[i] = r.x;
        xb[i] = r.y;
        xc[i] = r.z;
    }
    __syncwarp();

    // forward substitution: L y = r
    for (int i = 0; i < n; i++) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (int p = max(0, i - bw) + lane; p < i; p += 32) {
            float l = A[i * W + (bw - (i - p))];
            s0 += l * xa[p];
            s1 += l * xb[p];
            s2 += l * xc[p];
        }
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_down_sync(0xffffffff, s0, off);
            s1 += __shfl_down_sync(0xffffffff, s1, off);
            s2 += __shfl_down_sync(0xffffffff, s2, off);
        }
        if (lane == 0) {
            float inv = A[i * W + bw]; // stored 1/L_ii
            xa[i] = (xa[i] - s0) * inv;
            xb[i] = (xb[i] - s1) * inv;
            xc[i] = (xc[i] - s2) * inv;
        }
        __syncwarp();
    }

    // backward substitution: L^T x = y (column oriented)
    for (int i = n - 1; i >= 0; i--) {
        float inv = A[i * W + bw];
        float v0 = xa[i] * inv;
        float v1 = xb[i] * inv;
        float v2 = xc[i] * inv;
        __syncwarp(); // everybody has read y_i before it is overwritten
        for (int p = max(0, i - bw) + lane; p < i; p += 32) {
            float l = A[i * W + (bw - (i - p))];
            xa[p] -= l * v0;
            xb[p] -= l * v1;
            xc[p] -= l * v2;
        }
        if (lane == 0) {
            xa[i] = v0;
            xb[i] = v1;
            xc[i] = v2;
        }
        __syncwarp();
    }

    // scatter: dst = pscale * Ms^-1/2 * x  (optionally projected perpendicular to m)
    for (int i = lane; i < n; i += 32) {
        int lx, ly, lz;
        pc_decode(i, tx, ty, tz, perm, &lx, &ly, &lz);
        int gx = x0 + lx;
        int gy = y0 + ly;
        int gz = z0 + lz;
        if (gx >= 0 && gy >= 0 && gz >= 0 && gx < Nx && gy < Ny && gz < Nz) {
            int I = (gz * Ny + gy) * Nx + gx;
            bool act = pc_active(mx, my, mz, Ms_, Ms_mul, I);
            float f = pscale;
            if (act) {
                f = pscale / sqrtf(pc_par(Ms_, Ms_mul, I));
            }
            float3 v = make_float3(xa[i] * f, xb[i] * f, xc[i] * f);
            if (project != 0 && act) {
                float dp = v.x * mx[I] + v.y * my[I] + v.z * mz[I];
                v.x -= dp * mx[I];
                v.y -= dp * my[I];
                v.z -= dp * mz[I];
            }
            dstx[I] = v.x;
            dsty[I] = v.y;
            dstz[I] = v.z;
        }
    }
}
