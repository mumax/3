package cuda

import (
	"unsafe"

	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// ScaleVec: dst[i] = w[i] * src[i] for every component of the 3-vector field.
// w is a scalar (1-component) field. dst and src must be different slices.
// see precond.cu
func ScaleVec(dst, src, w *data.Slice) {
	util.Argument(dst.NComp() == 3 && src.NComp() == 3 && w.NComp() == 1)
	util.Argument(dst.Len() == src.Len() && dst.Len() == w.Len())
	N := dst.Len()
	cfg := make1DConf(N)

	k_scalevec_async(dst.DevPtr(X), dst.DevPtr(Y), dst.DevPtr(Z),
		src.DevPtr(X), src.DevPtr(Y), src.DevPtr(Z),
		w.DevPtr(0), N, cfg)
}

// Adds the exchange self-stiffness [T] to the scalar field d. see precond_exchange.cu
func AddPrecondExchange(d, m *data.Slice, Aex SymmLUT, Msat MSlice, regions *Bytes, mesh *data.Mesh) {
	c := mesh.CellSize()
	wx := float32(2 / (c[X] * c[X]))
	wy := float32(2 / (c[Y] * c[Y]))
	wz := float32(2 / (c[Z] * c[Z]))
	N := mesh.Size()
	pbc := mesh.PBC_code()
	cfg := make3DConf(N)
	k_addprecondexchange_async(d.DevPtr(0),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		unsafe.Pointer(Aex), regions.Ptr,
		wx, wy, wz, N[X], N[Y], N[Z], pbc, cfg)
}

// Adds the demag self-stiffness c*Ms [T] to the scalar field d (c = mu0/3). see precond_demag.cu
func AddPrecondDemag(d, m *data.Slice, Msat MSlice, c float32) {
	N := d.Len()
	cfg := make1DConf(N)
	k_addpreconddemag_async(d.DevPtr(0),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0), c, N, cfg)
}

// p = dmin/d, pinv = d/dmin (neutral 1 where d<=0). see precond_finalize.cu
func PrecondFinalize(p, pinv, d *data.Slice, dmin float32) {
	N := d.Len()
	cfg := make1DConf(N)
	k_precondfinalize_async(p.DevPtr(0), pinv.DevPtr(0), d.DevPtr(0), dmin, N, cfg)
}

// Adds the anisotropy stiffness scale [T] (uniaxial + cubic) to the scalar field d. see precond_anis.cu
func AddPrecondAnisotropy(d, m *data.Slice, Msat, Ku1, Ku2, Kc1, Kc2, Kc3 MSlice) {
	N := d.Len()
	cfg := make1DConf(N)
	k_addprecondanis_async(d.DevPtr(0),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		Ku1.DevPtr(0), Ku1.Mul(0),
		Ku2.DevPtr(0), Ku2.Mul(0),
		Kc1.DevPtr(0), Kc1.Mul(0),
		Kc2.DevPtr(0), Kc2.Mul(0),
		Kc3.DevPtr(0), Kc3.Mul(0),
		N, cfg)
}

// ---- Block Jacobi (see precond_blockfactor.cu / precond_blocksolve.cu / precond_blockmatvec.cu) ----

// Factorizes the tile-restricted exchange(+self terms) matrices into L (banded Cholesky, tile-major).
// perm encodes the axis order inside a tile (fastest first, 2 bits per axis, 0=x 1=y 2=z).
// One warp per (tile, system): ncf=1 (isotropic) or ncf=3 (per-component diagonal d+kd[c]*Ms).
// stats (3 floats, initialised to {0, 0, 3e38}) receives the pivot statistics.
func PrecondBlockFactor(L, d, m *data.Slice, Msat MSlice, Aex SymmLUT, regions *Bytes, mesh *data.Mesh,
	tile [3]int, perm, bw int, nTiles, off [3]int, shift float32, kd [3]float32, ncf int, stats *data.Slice) {
	c := mesh.CellSize()
	wx := float32(2 / (c[X] * c[X]))
	wy := float32(2 / (c[Y] * c[Y]))
	wz := float32(2 / (c[Z] * c[Z]))
	N := mesh.Size()
	T := nTiles[X] * nTiles[Y] * nTiles[Z]
	cfg := make1DConf(32 * T * ncf)
	k_precondblockfactor_async(L.DevPtr(0), d.DevPtr(0),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		unsafe.Pointer(Aex), regions.Ptr,
		wx, wy, wz,
		N[X], N[Y], N[Z],
		tile[X], tile[Y], tile[Z], perm, bw,
		nTiles[X], nTiles[Y], nTiles[Z],
		off[X], off[Y], off[Z],
		shift, kd[X], kd[Y], kd[Z], ncf, stats.DevPtr(0), cfg)
}

// dst = pscale * K_b^-1 src. If project, dst is made perpendicular to m. dst and src must differ.
// scratch must hold 3 floats per cell of every tile. One warp per tile.
func PrecondBlockSolve(dst, src, L, scratch, m *data.Slice, Msat MSlice, mesh *data.Mesh,
	tile [3]int, perm, bw int, nTiles, off [3]int, pscale float32, project bool) {
	util.Argument(dst.NComp() == 3 && src.NComp() == 3)
	N := mesh.Size()
	T := nTiles[X] * nTiles[Y] * nTiles[Z]
	cfg := make1DConf(32 * T)
	proj := 0
	if project {
		proj = 1
	}
	k_precondblocksolve_async(dst.DevPtr(X), dst.DevPtr(Y), dst.DevPtr(Z),
		src.DevPtr(X), src.DevPtr(Y), src.DevPtr(Z),
		L.DevPtr(0), scratch.DevPtr(0),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		pscale, proj,
		N[X], N[Y], N[Z],
		tile[X], tile[Y], tile[Z], perm, bw,
		nTiles[X], nTiles[Y], nTiles[Z],
		off[X], off[Y], off[Z], cfg)
}

// dst = (1/pscale) * K_b src (inverse of PrecondBlockSolve). dst and src must differ.
func PrecondBlockMatVec(dst, src, d, m *data.Slice, Msat MSlice, Aex SymmLUT, regions *Bytes, mesh *data.Mesh,
	tile, off [3]int, invscale, shift float32, kd [3]float32) {
	util.Argument(dst.NComp() == 3 && src.NComp() == 3)
	c := mesh.CellSize()
	wx := float32(2 / (c[X] * c[X]))
	wy := float32(2 / (c[Y] * c[Y]))
	wz := float32(2 / (c[Z] * c[Z]))
	N := mesh.Size()
	cfg := make3DConf(N)
	k_precondblockmatvec_async(dst.DevPtr(X), dst.DevPtr(Y), dst.DevPtr(Z),
		src.DevPtr(X), src.DevPtr(Y), src.DevPtr(Z),
		d.DevPtr(0),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		unsafe.Pointer(Aex), regions.Ptr,
		wx, wy, wz, invscale, shift, kd[X], kd[Y], kd[Z],
		N[X], N[Y], N[Z],
		tile[X], tile[Y], tile[Z],
		off[X], off[Y], off[Z], cfg)
}

// dst = |Ms| * src for a 3-vector field (Ms may be uniform or per cell). see precond_msmul.cu
func PrecondMsMul(dst, src *data.Slice, Msat MSlice) {
	util.Argument(dst.NComp() == 3 && src.NComp() == 3)
	N := dst.Len()
	cfg := make1DConf(N)
	k_precondmsmul_async(dst.DevPtr(X), dst.DevPtr(Y), dst.DevPtr(Z),
		src.DevPtr(X), src.DevPtr(Y), src.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0), N, cfg)
}

// Per-component variant of PrecondBlockSolve: dst_c = pscale * K_b,c^-1 src_c with one factorization per
// component (factor built with ncf=3). NOT projected perpendicular to m: call PrecondTangent afterwards.
// One warp per (tile, component). scratch must hold 3 floats per cell of every tile.
func PrecondBlockSolve3(dst, src, L, scratch, m *data.Slice, Msat MSlice, mesh *data.Mesh,
	tile [3]int, perm, bw int, nTiles, off [3]int, pscale float32) {
	util.Argument(dst.NComp() == 3 && src.NComp() == 3)
	N := mesh.Size()
	T := nTiles[X] * nTiles[Y] * nTiles[Z]
	cfg := make1DConf(32 * 3 * T)
	k_precondblocksolve3_async(dst.DevPtr(X), dst.DevPtr(Y), dst.DevPtr(Z),
		src.DevPtr(X), src.DevPtr(Y), src.DevPtr(Z),
		L.DevPtr(0), scratch.DevPtr(0),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		pscale,
		N[X], N[Y], N[Z],
		tile[X], tile[Y], tile[Z], perm, bw,
		nTiles[X], nTiles[Y], nTiles[Z],
		off[X], off[Y], off[Z], cfg)
}

// v -= (v.m) m in place, for non-empty cells. see precond_tangent.cu
func PrecondTangent(v, m *data.Slice) {
	util.Argument(v.NComp() == 3 && m.NComp() == 3)
	N := v.Len()
	cfg := make1DConf(N)
	k_precondtangent_async(v.DevPtr(X), v.DevPtr(Y), v.DevPtr(Z),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z), N, cfg)
}
