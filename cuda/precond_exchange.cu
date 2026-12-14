#include <stdint.h>
#include "exchange.h"
#include "float3.h"
#include "stencil.h"
#include "amul.h"

// Adds the self-coupling (diagonal block) stiffness of the exchange field to d [Tesla]:
//
//     d_i += (1/Ms_i) * sum_{existing neighbors j} w_dir * |A_ij|
//
// The bond stiffness on the unit sphere is w*A_ij*(m_i.m_j)/Ms_i (flat-space curvature plus the
// m.B constraint shift): +|A_ij| for a ferromagnetic bond with aligned spins AND for an
// antiferromagnetic bond (A_ij < 0) with antiparallel spins, so the diagonal uses |A_ij| and stays
// positive. The signs of A_ij are kept in the off-diagonal couplings of the block matrices.
//
// i.e. -dB_ex,i/dm_i. It is isotropic (scalar * identity). This mirrors addexchange
// exactly (same region lookup, PBC handling, 2D/3D handling), except that a neighbor
// only contributes if it exists: clamped boundary neighbors (i_ == I) and empty
// neighbors (m == 0) contribute nothing to B in addexchange, so nothing here either.
extern "C" __global__ void
addprecondexchange(float* __restrict__ d,
                   float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                   float* __restrict__ Ms_, float Ms_mul,
                   float* __restrict__ aLUT2d, uint8_t* __restrict__ regions,
                   float wx, float wy, float wz, int Nx, int Ny, int Nz, uint8_t PBC) {

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= Nx || iy >= Ny || iz >= Nz) {
        return;
    }

    int I = idx(ix, iy, iz);
    float3 m0 = make_float3(mx[I], my[I], mz[I]);

    if (is0(m0)) {
        return;
    }

    uint8_t r0 = regions[I];
    float sum = 0.0f;

    int i_;
    float3 m_;

    // left
    i_ = idx(lclampx(ix-1), iy, iz);
    m_ = make_float3(mx[i_], my[i_], mz[i_]);
    if (i_ != I && !is0(m_)) { sum += wx * fabsf(aLUT2d[symidx(r0, regions[i_])]); }

    // right
    i_ = idx(hclampx(ix+1), iy, iz);
    m_ = make_float3(mx[i_], my[i_], mz[i_]);
    if (i_ != I && !is0(m_)) { sum += wx * fabsf(aLUT2d[symidx(r0, regions[i_])]); }

    // back
    i_ = idx(ix, lclampy(iy-1), iz);
    m_ = make_float3(mx[i_], my[i_], mz[i_]);
    if (i_ != I && !is0(m_)) { sum += wy * fabsf(aLUT2d[symidx(r0, regions[i_])]); }

    // front
    i_ = idx(ix, hclampy(iy+1), iz);
    m_ = make_float3(mx[i_], my[i_], mz[i_]);
    if (i_ != I && !is0(m_)) { sum += wy * fabsf(aLUT2d[symidx(r0, regions[i_])]); }

    if (Nz != 1) {
        // bottom
        i_ = idx(ix, iy, lclampz(iz-1));
        m_ = make_float3(mx[i_], my[i_], mz[i_]);
        if (i_ != I && !is0(m_)) { sum += wz * fabsf(aLUT2d[symidx(r0, regions[i_])]); }

        // top
        i_ = idx(ix, iy, hclampz(iz+1));
        m_ = make_float3(mx[i_], my[i_], mz[i_]);
        if (i_ != I && !is0(m_)) { sum += wz * fabsf(aLUT2d[symidx(r0, regions[i_])]); }
    }

    d[I] += sum * inv_Msat(Ms_, Ms_mul, I);
}
