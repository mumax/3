#include <stdint.h>
#include "exchange.h"
#include "float3.h"

static __device__ inline float pc_par(float* __restrict__ arr, float mul, int i) {
    return (arr == NULL) ? mul : mul * arr[i];
}

// A cell takes part in the block system only if it is non-empty (m != 0) and has Ms > 0.
static __device__ inline bool pc_active(float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                                        float* __restrict__ Ms_, float Ms_mul, int I) {
    float3 m = make_float3(mx[I], my[I], mz[I]);
    return !is0(m) && pc_par(Ms_, Ms_mul, I) > 0.0f;
}

// Linear ordering of the cells inside a tile. perm encodes the axis order, fastest first:
// p0 = perm&3, p1 = (perm>>2)&3, p2 = (perm>>4)&3 with 0=x, 1=y, 2=z.
// (The host puts the thinnest axis first, which minimizes the matrix bandwidth.)
static __device__ inline int pc_ext(int axis, int tx, int ty, int tz) {
    return (axis == 0) ? tx : ((axis == 1) ? ty : tz);
}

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

// distance in the linear tile index between cells that are neighbours along `axis`
static __device__ inline int pc_stride(int axis, int tx, int ty, int tz, int perm) {
    int p0 = perm & 3;
    int p1 = (perm >> 2) & 3;
    if (axis == p0) {
        return 1;
    }
    int e0 = pc_ext(p0, tx, ty, tz);
    if (axis == p1) {
        return e0;
    }
    return e0 * pc_ext(p1, tx, ty, tz);
}

// Block-Jacobi preconditioner, setup. ONE WARP PER (TILE, SYSTEM) (launch with 32*T*ncf threads).
// ncf = 1: one system per tile, solving all 3 components (isotropic stiffness, kx=ky=kz=0).
// ncf = 3: one system per tile and component c, with the diagonal d_i + k_c*Ms_i (axis-aligned
//          tensor, e.g. the demag self-term mu0*Ms*(N_cc - 1/3)); factor index = 3*tile + c.
//
// The grid is cut into tiles of tx*ty*tz cells (smaller at the grid edge; padded cells and
// empty/Ms=0 cells are decoupled identity rows). For each tile we assemble the symmetric
// matrix  S = Ms^-1/2 (Ms K) Ms^-1/2  restricted to the tile, with
//     S_ii = d_i * (1+shift)                         (full self-stiffness [T], incl. couplings
//                                                      to neighbours outside the tile)
//     S_ij = -w_dir * A_ij / sqrt(Ms_i * Ms_j)       (only neighbours inside the tile and non-empty)
// and compute its banded Cholesky factor S = L L^T in place (right-looking, lanes share the
// trailing update). Storage per tile is tile-major: row i occupies W=bw+1 consecutive floats,
// column j sits at offset bw-(i-j), the diagonal at offset bw, which holds 1/L_ii (not L_ii).
// Couplings across a periodic boundary are dropped (they are in d_i, but not off-diagonal).
extern "C" __global__ void
precondblockfactor(float* __restrict__ L,
                   float* __restrict__ d,
                   float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                   float* __restrict__ Ms_, float Ms_mul,
                   float* __restrict__ aLUT2d, uint8_t* __restrict__ regions,
                   float wx, float wy, float wz,
                   int Nx, int Ny, int Nz,
                   int tx, int ty, int tz, int perm, int bw,
                   int nTx, int nTy, int nTz,
                   int ox, int oy, int oz,
                   float shift,
                   float kx, float ky, float kz, int ncf,
                   float* stats) {

    int gtid = ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    int gwarp = gtid >> 5;          // one warp per (tile, system); ncf systems per tile
    int lane = gtid & 31;
    int T = nTx * nTy * nTz;
    int tile = gwarp / ncf;
    int comp = (ncf == 3) ? (gwarp % 3) : 0;
    float kc = (comp == 0) ? kx : ((comp == 1) ? ky : kz);   // extra diagonal per unit Ms for this component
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

    float* A = L + (size_t)gwarp * (size_t)n * (size_t)W;

    for (int e = lane; e < n * W; e += 32) {
        A[e] = 0.0f;
    }
    __syncwarp();

    // assemble the lower triangle, one row per lane
    for (int i = lane; i < n; i += 32) {
        int lx, ly, lz;
        pc_decode(i, tx, ty, tz, perm, &lx, &ly, &lz);
        int gx = x0 + lx;
        int gy = y0 + ly;
        int gz = z0 + lz;

        float diag = 1.0f;
        if (gx >= 0 && gy >= 0 && gz >= 0 && gx < Nx && gy < Ny && gz < Nz) {
            int I = (gz * Ny + gy) * Nx + gx;
            if (pc_active(mx, my, mz, Ms_, Ms_mul, I)) {
                float ms_i = pc_par(Ms_, Ms_mul, I);
                diag = (d[I] + kc * ms_i) * (1.0f + shift);
                uint8_t r0 = regions[I];

                for (int dir = 0; dir < 3; dir++) {
                    bool has;
                    int J;
                    float w;
                    if (dir == 0)      { has = (lx > 0 && gx > 0); J = I - 1;       w = wx; }
                    else if (dir == 1) { has = (ly > 0 && gy > 0); J = I - Nx;      w = wy; }
                    else               { has = (lz > 0 && gz > 0); J = I - Nx * Ny; w = wz; }

                    if (has && pc_active(mx, my, mz, Ms_, Ms_mul, J)) {
                        int delta = pc_stride(dir, tx, ty, tz, perm);
                        float a = aLUT2d[symidx(r0, regions[J])];
                        float ms_j = pc_par(Ms_, Ms_mul, J);
                        A[i * W + (bw - delta)] = -w * a * rsqrtf(ms_i * ms_j);
                    }
                }
            }
        }
        A[i * W + bw] = diag;
    }
    __syncwarp();

    // banded Cholesky, right-looking
    int nbad = 0;          // pivots that were not positive (clamped)
    float pmin = 3.0e38f;  // smallest pivot relative to the assembled diagonal (active cells only)
    for (int k = 0; k < n; k++) {
        float akk = A[k * W + bw];
        if (!(akk > 0.0f)) {
            akk = 1e-6f; // matrix not positive definite (or lost to round-off): clamp and count
            nbad++;
        }
        if (lane == 0) {
            int lx, ly, lz;
            pc_decode(k, tx, ty, tz, perm, &lx, &ly, &lz);
            int gx = x0 + lx;
            int gy = y0 + ly;
            int gz = z0 + lz;
            if (gx >= 0 && gy >= 0 && gz >= 0 && gx < Nx && gy < Ny && gz < Nz) {
                int I = (gz * Ny + gy) * Nx + gx;
                if (pc_active(mx, my, mz, Ms_, Ms_mul, I)) {
                    pmin = fminf(pmin, akk / ((d[I] + kc * pc_par(Ms_, Ms_mul, I)) * (1.0f + shift)));
                }
            }
        }
        float inv = 1.0f / sqrtf(akk);
        __syncwarp(); // everybody has read akk before the diagonal slot is overwritten
        if (lane == 0) {
            A[k * W + bw] = inv;
        }

        int amax = min(bw, n - 1 - k);

        // scale column k: L_ik = S_ik / L_kk
        for (int a = 1 + lane; a <= amax; a += 32) {
            A[(k + a) * W + (bw - a)] *= inv;
        }
        __syncwarp();

        // trailing update: S_ij -= L_ik L_jk for i,j in k+1..k+amax, j <= i
        for (int a = 1; a <= amax; a++) {
            float la = A[(k + a) * W + (bw - a)];
            for (int b = 1 + lane; b <= a; b += 32) {
                A[(k + a) * W + (bw - (a - b))] -= la * A[(k + b) * W + (bw - b)];
            }
        }
        __syncwarp();
    }

    // statistics (stats[2] must be initialised to a large positive value; positive floats order like ints):
    //   stats[0] = number of tiles with a clamped pivot, stats[1] = number of clamped pivots,
    //   stats[2] = smallest relative pivot over all tiles
    if (lane == 0) {
        atomicMin((int*)&stats[2], __float_as_int(pmin));
        if (nbad > 0) {
            atomicAdd(&stats[0], 1.0f);
            atomicAdd(&stats[1], (float)nbad);
        }
    }
}
