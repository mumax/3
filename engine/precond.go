package engine

// Preconditioner for Minimize: point Jacobi (default) or block Jacobi.
//
// Each enabled term adds its self-coupling stiffness d_i [Tesla] (= -dB_i/dm_i) to a
// scalar field d. Then
//   point Jacobi (MinimizerPrecondBlock = 0):  P = dmin/d_i                 (per cell)
//   block Jacobi (MinimizerPrecondBlock = b):  P = dmin * K_b^-1,
// where K_b is the stiffness matrix restricted to b x b (x b) tiles: it keeps the exchange
// coupling between cells inside a tile (solved exactly with a banded Cholesky factorization)
// and drops the coupling between tiles. b = 1 is point Jacobi, computed through the block code.
//
// Inside a tile the cells are ordered with the thinnest axis fastest, which minimizes the
// bandwidth of the tile matrix (e.g. 8x8x4: bandwidth 32 instead of 64).
//
// With MinimizerPrecondOverlap = true a second tiling, shifted by half a tile along every axis that has
// several tiles, is added (tilings A and B, with P_A = Kt_A^-1 and P_B = Kt_B^-1, Kt = K/dmin), which couples
// the tiles. The two are combined
//   additively (default):                      P = (P_A + P_B)/2
//   multiplicatively (MinimizerPrecondMultiplicative = true, implies the second tiling):
//                                              symmetrized Schwarz sweep A, B, A with the full model stiffness K
//                                              for the residuals: x = P_A r; x += P_B (r - K x); x += P_A (r - K x).
//                                              Costs 3 tile solves and 2 full-K matvecs per application.
//
// P is symmetric positive definite (BB step sizes and the Cayley step need that), for any parameters:
//  - additive: a sum of SPD operators.
//  - multiplicative: the tile matrix K_k has the same diagonal as K and differs only by the bonds that cross tile
//    boundaries. Each such bond contributes at most its own diagonal term (2|x_i x_j|/sqrt(Ms_i Ms_j) <=
//    x_i^2/Ms_i + x_j^2/Ms_j, valid for either sign of the exchange constant), and that term is part of K_k.
//    Hence K <= 2 K_k, the eigenvalues of P_k K lie in (0, 2], and strictly below 2 as soon as the shift, the
//    demag self-term or the anisotropy scale adds diagonal. Then G_k = I - P_k K are K-self-adjoint contractions,
//    the error operator G_A G_B G_A has K-norm < 1, and P = (I - G_A G_B G_A) K^-1 is SPD. This is why
//    MinimizerPrecondShift must stay > 0.
// P^-1 is never needed: the BB1 numerator s.P^-1 s is evaluated as h*(s.k_old) (see minimizer.go).
//
// With MinimizerPrecondCache = true the factorization is kept between Minimize() calls and
// reused as long as the stiffness field, the exchange table, the mesh and the settings are unchanged.

import (
	"fmt"
	"math"
	"sort"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/mag"
	"github.com/mumax/3/util"
)

const precondMaxTile = 4096 // max cells per tile (sanity limit)

var (
	PrecondExchange       = true  // include exchange self-stiffness
	PrecondDemag          = true  // include demag self-stiffness (mu0*Ms/3)
	PrecondAnis           = true  // include anisotropy-field stiffness scale (uniaxial + cubic)
	PrecondBlock          = 0     // 0: point Jacobi; b>=1: block Jacobi with b x b (x b) tiles
	PrecondShift          = 1e-3  // relative diagonal shift of the block matrices (regularizes isolated blocks; keeps P strictly SPD)
	PrecondCache          = false // keep the block factorization between Minimize() calls (block Jacobi only)
	PrecondOverlap        = false // add a second, shifted tiling and average the two preconditioners (block Jacobi only)
	PrecondMultiplicative = false // combine the two tilings multiplicatively (symmetrized A,B,A sweep); implies the second tiling
	PrecondTensor         = false // per-component stiffness: demag self-term with its axis-dependent factors (needs block >= 1)

	precondCache *precond // the cached preconditioner, if any
)

func init() {
	DeclVar("MinimizerPrecondExchange", &PrecondExchange, "Include exchange term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondAnis", &PrecondAnis, "Include anisotropy term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondDemag", &PrecondDemag, "Include demag self-term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondBlock", &PrecondBlock, "Minimize preconditioner block size: 0 = point Jacobi, b>=1 = block Jacobi with b x b (x b) tiles (default 0)")
	DeclVar("MinimizerPrecondShift", &PrecondShift, "Relative diagonal shift of the block Jacobi matrices (default 1e-3). Keep it > 0: it guarantees that the preconditioner stays positive definite")
	DeclVar("MinimizerPrecondCache", &PrecondCache, "Reuse the block Jacobi factorization between Minimize() calls while the stiffness field, exchange table and mesh are unchanged (default false)")
	DeclVar("MinimizerPrecondTensor", &PrecondTensor, "Use the per-component demag self-term mu0*Ms*N_cc in the Minimize preconditioner instead of its scalar average (block Jacobi; uses b=1 if MinimizerPrecondBlock=0). No effect for cubic cells. Default false")
	DeclVar("MinimizerPrecondOverlap", &PrecondOverlap, "Block Jacobi with two overlapping tilings (the second shifted by half a tile) averaged, which couples neighbouring tiles; costs two solves per application (default false)")
	DeclVar("MinimizerPrecondMultiplicative", &PrecondMultiplicative, "Combine the two overlapping tilings multiplicatively (symmetrized sweep A, B, A with the full stiffness matrix for the residuals) instead of averaging them; implies MinimizerPrecondOverlap. Costs 3 tile solves and 2 stiffness matvecs per application, but converges much faster (default false)")
	DeclFunc("MinimizerPrecondReset", ResetPrecondCache, "Discard the cached block Jacobi factorization")
}

// One tiling of the grid: tile origins are shifted by off cells along each axis; nTiles tiles per axis.
type tiling struct {
	L      *data.Slice // banded Cholesky factors of all tile systems of this tiling
	nTiles [3]int
	off    [3]int
}

// Everything the minimizer needs to apply the preconditioner during one Minimize() call.
type precond struct {
	block int // 0: point Jacobi (p); >0: block Jacobi

	// point Jacobi
	p *data.Slice

	// block Jacobi
	d, scratch   *data.Slice    // stiffness field [T]; solve scratch
	til          []tiling       // 1 tiling, or 2 with overlap
	mult         bool           // two tilings combined multiplicatively (otherwise averaged)
	tmp          [2]*data.Slice // work space to combine the two tilings
	ms           cuda.MSlice
	hasMs        bool
	aex          cuda.SymmLUT
	reg          *cuda.Bytes
	mesh         *data.Mesh
	tile         [3]int // tile size (the same for all tilings)
	perm, bw     int
	ncf          int        // factorizations per tile: 1 (isotropic) or 3 (per component)
	kd           [3]float32 // extra diagonal per unit Ms for each component (tensor mode)
	scale, shift float32

	// what the factorization was built from (cache validation)
	size [3]int
	cell [3]float64
	lex  [NREGION * (NREGION + 1) / 2]float32
}

// dst = P_k src for tiling k (one block-Jacobi preconditioner). The per-component variant (ncf=3) is not projected.
func (pc *precond) solveTiling(k int, dst, src, m *data.Slice, project bool) {
	t := pc.til[k]
	if pc.ncf == 3 {
		cuda.PrecondBlockSolve3(dst, src, t.L, pc.scratch, m, pc.ms, pc.mesh, pc.tile, pc.perm, pc.bw, t.nTiles, t.off, pc.scale)
		return
	}
	cuda.PrecondBlockSolve(dst, src, t.L, pc.scratch, m, pc.ms, pc.mesh, pc.tile, pc.perm, pc.bw, t.nTiles, t.off, pc.scale, project)
}

// dst = K src with the full (untruncated) stiffness: a "tile" that spans the whole grid. Same normalization
// and neighbour rules as the tile matrices, so that those differ from K only by the dropped bonds.
func (pc *precond) matvecFull(dst, src, m *data.Slice) {
	cuda.PrecondBlockMatVec(dst, src, pc.d, m, pc.ms, pc.aex, pc.reg, pc.mesh, pc.size, [3]int{}, 1/pc.scale, pc.shift, pc.kd)
}

// dst = P_sym src, symmetrized multiplicative Schwarz (A, B, A) with the full stiffness K for the residuals:
//
//	x = P_A r;  x += P_B (r - K x);  x += P_A (r - K x).
//
// Result not projected. dst and src must differ.
func (pc *precond) applyMultiplicative(dst, src, m *data.Slice) {
	t0, t1 := pc.tmp[0], pc.tmp[1]
	pc.solveTiling(0, dst, src, m, false)
	pc.matvecFull(t0, dst, m)
	cuda.Madd2(t0, src, t0, 1, -1) // r1 = r - K x
	pc.solveTiling(1, t1, t0, m, false)
	cuda.Madd2(dst, dst, t1, 1, 1)
	pc.matvecFull(t0, dst, m)
	cuda.Madd2(t0, src, t0, 1, -1) // r2 = r - K x
	pc.solveTiling(0, t1, t0, m, false)
	cuda.Madd2(dst, dst, t1, 1, 1)
}

// dst = P src. If project, the result is made perpendicular to m (point Jacobi with a scalar P is already
// tangent). With two tilings P is the average (P_A + P_B)/2, or the multiplicative combination.
// dst and src must be different slices.
func (pc *precond) apply(dst, src, m *data.Slice, project bool) {
	if pc.block == 0 {
		cuda.ScaleVec(dst, src, pc.p)
		return
	}
	switch {
	case len(pc.til) == 1:
		pc.solveTiling(0, dst, src, m, project)
	case pc.mult:
		pc.applyMultiplicative(dst, src, m)
		if project {
			cuda.PrecondTangent(dst, m)
		}
		return
	default:
		pc.solveTiling(0, pc.tmp[0], src, m, project)
		pc.solveTiling(1, pc.tmp[1], src, m, project)
		cuda.Madd2(dst, pc.tmp[0], pc.tmp[1], 0.5, 0.5)
	}
	if pc.ncf == 3 && project {
		cuda.PrecondTangent(dst, m)
	}
}

func (pc *precond) free() {
	if pc.p != nil {
		pc.p.Free()
		pc.p = nil
	}
	for i := range pc.til {
		if pc.til[i].L != nil {
			pc.til[i].L.Free()
			pc.til[i].L = nil
		}
	}
	for i := range pc.tmp {
		if pc.tmp[i] != nil {
			pc.tmp[i].Free()
			pc.tmp[i] = nil
		}
	}
	if pc.scratch != nil {
		pc.scratch.Free()
		pc.scratch = nil
	}
	if pc.d != nil {
		cuda.Recycle(pc.d)
		pc.d = nil
	}
	if pc.hasMs {
		pc.ms.Recycle()
		pc.hasMs = false
	}
}

// Called by Minimize() when it is done with pc: frees it unless it is the cached one.
func releasePrecond(pc *precond) {
	if pc != nil && pc != precondCache {
		pc.free()
	}
}

// Discards the cached factorization (it is also rebuilt automatically when it no longer matches).
func ResetPrecondCache() {
	if precondCache != nil {
		precondCache.free()
		precondCache = nil
	}
}

// Is the cached factorization still valid for the freshly computed stiffness field d?
// The check is exact: same settings, mesh and exchange table, and bitwise-equal d.
func (pc *precond) matches(d *data.Slice, block, ncf, ntil int, kd [3]float32, size [3]int, mesh *data.Mesh, mult bool) bool {
	if pc.block != block || pc.ncf != ncf || len(pc.til) != ntil || pc.mult != mult || pc.kd != kd || pc.size != size || pc.shift != float32(PrecondShift) {
		return false
	}
	if pc.cell != mesh.CellSize() || pc.lex != lex2.lut {
		return false
	}
	tmp := cuda.Buffer(1, size)
	defer cuda.Recycle(tmp)
	cuda.Madd2(tmp, d, pc.d, 1, -1)
	return cuda.MaxAbs(tmp) == 0
}

func precondMin(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// Number of tiles per axis when the tile origins are shifted by off cells.
func tilingCounts(N, tile, off [3]int) (nt [3]int) {
	for i := 0; i < 3; i++ {
		nt[i] = (N[i] + off[i] + tile[i] - 1) / tile[i]
	}
	return
}

// Tile layout: tiles of up to b cells per axis (a single layer in 2D), tile counts per axis,
// the axis order inside a tile (perm: 2 bits per axis, fastest first, 0=x 1=y 2=z; thinnest
// axis fastest) and the resulting half-bandwidth of the tile matrices.
func blockLayout(b int, N [3]int) (tile, nTiles [3]int, perm, bw int) {
	for i := 0; i < 3; i++ {
		tile[i] = precondMin(b, N[i])
	}
	if N[2] == 1 {
		tile[2] = 1
	}
	for i := 0; i < 3; i++ {
		nTiles[i] = (N[i] + tile[i] - 1) / tile[i]
	}
	axes := []int{0, 1, 2}
	sort.SliceStable(axes, func(i, j int) bool { return tile[axes[i]] < tile[axes[j]] })
	perm = axes[0] | axes[1]<<2 | axes[2]<<4
	stride := 1
	for _, a := range axes {
		if tile[a] > 1 {
			bw = stride // neighbours along this axis are `stride` apart in the linear index
		}
		stride *= tile[a]
	}
	return
}

func buildPrecond(size [3]int) *precond {
	m := M.Buffer()
	mesh := M.Mesh()

	if !PrecondCache {
		ResetPrecondCache()
	}

	d := cuda.Buffer(1, size)
	cuda.Memset(d, 0)
	Ms := Msat.MSlice()

	if PrecondExchange {
		cuda.AddPrecondExchange(d, m, lex2.Gpu(), Ms, regions.Gpu(), mesh)
	}
	if PrecondDemag && EnableDemag {
		cuda.AddPrecondDemag(d, m, Ms, float32(mag.Mu0/3))
	}
	if PrecondAnis && (Ku1.nonZero() || Ku2.nonZero() || Kc1.nonZero() || Kc2.nonZero() || Kc3.nonZero()) {
		ku1 := Ku1.MSlice()
		defer ku1.Recycle()
		ku2 := Ku2.MSlice()
		defer ku2.Recycle()
		kc1 := Kc1.MSlice()
		defer kc1.Recycle()
		kc2 := Kc2.MSlice()
		defer kc2.Recycle()
		kc3 := Kc3.MSlice()
		defer kc3.Recycle()
		cuda.AddPrecondAnisotropy(d, m, Ms, ku1, ku2, kc1, kc2, kc3)
	}

	block := PrecondBlock
	if block > 0 && !PrecondExchange {
		util.Log("precond: block Jacobi needs the exchange term (MinimizerPrecondExchange=true); using point Jacobi instead")
		block = 0
	}

	// per-component (tensor) stiffness: demag self-term mu0*Ms*N_cc instead of its scalar average mu0*Ms/3.
	// kd[c] is the difference, so the sum over components of the extra diagonal is zero.
	ncf := 1
	var kd [3]float32
	if PrecondTensor && PrecondExchange {
		if !(PrecondDemag && EnableDemag) {
			util.Log("precond: MinimizerPrecondTensor only affects the demag term, which is off; ignoring it")
		} else if nx, ny, nz, ok := demagSelfFactors(mesh.CellSize()[0], mesh.CellSize()[1], mesh.CellSize()[2]); !ok {
			util.Log("precond: could not compute the self demag factors; ignoring MinimizerPrecondTensor")
		} else if math.Max(math.Abs(nx-1.0/3), math.Max(math.Abs(ny-1.0/3), math.Abs(nz-1.0/3))) < 1e-4 {
			// cubic cells: the tensor option has no effect
		} else {
			ncf = 3
			kd = [3]float32{float32(mag.Mu0 * (nx - 1.0/3)), float32(mag.Mu0 * (ny - 1.0/3)), float32(mag.Mu0 * (nz - 1.0/3))}
			if block == 0 {
				block = 1 // point Jacobi through the block code
			}
		}
	}

	// tilings: tiles of up to `block` cells per axis. With overlap (or the multiplicative variant) a second
	// tiling, shifted by half a tile along every axis that has several tiles (a tile spanning a whole axis has
	// no boundary to move), is added.
	var tile [3]int
	var perm, bw int
	var offB [3]int
	ntil := 1
	if block > 0 {
		var nTiles0 [3]int
		tile, nTiles0, perm, bw = blockLayout(block, size)
		if PrecondOverlap || PrecondMultiplicative {
			for a := 0; a < 3; a++ {
				if tile[a] > 1 && nTiles0[a] > 1 {
					offB[a] = tile[a] / 2
				}
			}
			if offB != ([3]int{}) {
				ntil = 2
			} else {
				util.Log("precond: overlap requested but there is no axis to shift (tiles of one cell, or one tile along every axis); using one tiling")
			}
		}
	}
	mult := PrecondMultiplicative && ntil == 2
	if PrecondMultiplicative && !mult && block == 0 {
		util.Log("precond: MinimizerPrecondMultiplicative needs block Jacobi (MinimizerPrecondBlock >= 2); ignoring it")
	}

	// cache hit: keep the factorization, refresh the handles that may have moved
	if PrecondCache && block > 0 && precondCache != nil && precondCache.matches(d, block, ncf, ntil, kd, size, mesh, mult) {
		pc := precondCache
		cuda.Recycle(d)
		pc.ms.Recycle()
		pc.ms = Ms
		pc.aex = lex2.Gpu()
		pc.reg = regions.Gpu()
		pc.mesh = mesh
		return pc
	}
	ResetPrecondCache()

	// smallest positive stiffness, used to normalize (one device->host copy)
	dmin := float32(0)
	for _, v := range d.HostCopy().Host()[0] {
		if v > 0 && (dmin == 0 || v < dmin) {
			dmin = v
		}
	}

	pc := &precond{}

	// no stiffness anywhere: neutral preconditioner P = 1
	if dmin == 0 {
		pc.p = cuda.NewSlice(1, size)
		cuda.Memset(pc.p, 1)
		cuda.Recycle(d)
		Ms.Recycle()
		return pc
	}

	// point Jacobi
	if block == 0 {
		pc.p = cuda.NewSlice(1, size)
		pinv := cuda.NewSlice(1, size) // P^-1 is not needed, but the kernel writes it
		cuda.PrecondFinalize(pc.p, pinv, d, dmin)
		pinv.Free()
		cuda.Recycle(d)
		Ms.Recycle()
		return pc
	}

	// block Jacobi: one factorization per tiling and tile system
	n := tile[0] * tile[1] * tile[2]
	if n > precondMaxTile {
		util.Fatal(fmt.Sprintf("MinimizerPrecondBlock=%d: tile has %d cells, max is %d", block, n, precondMaxTile))
	}
	offs := [][3]int{{0, 0, 0}}
	if ntil == 2 {
		offs = append(offs, offB)
	}
	var tilings []tiling
	nLtot, nTmax, nSys := 0, 0, 0
	for _, o := range offs {
		nt := tilingCounts(size, tile, o)
		tilings = append(tilings, tiling{nTiles: nt, off: o})
		nT := nt[0] * nt[1] * nt[2]
		nLtot += nT * n * (bw + 1) * ncf
		nSys += nT * ncf
		if nT > nTmax {
			nTmax = nT
		}
	}
	if float64(nLtot)*4 > 4e9 {
		util.Fatal(fmt.Sprintf("MinimizerPrecondBlock=%d: factor storage would be %.1f GB", block, float64(nLtot)*4/1e9))
	}

	pc.block = block
	pc.ncf, pc.kd = ncf, kd
	pc.d = d
	pc.ms, pc.hasMs = Ms, true
	pc.aex = lex2.Gpu()
	pc.reg = regions.Gpu()
	pc.mesh = mesh
	pc.tile, pc.perm, pc.bw = tile, perm, bw
	pc.scale = dmin
	pc.shift = float32(PrecondShift)
	pc.size = size
	pc.cell = mesh.CellSize()
	pc.lex = lex2.lut
	pc.til = tilings
	pc.mult = mult
	pc.scratch = cuda.NewSlice(1, [3]int{3 * n * nTmax, 1, 1})
	if ntil == 2 {
		pc.tmp[0] = cuda.NewSlice(3, size)
		pc.tmp[1] = cuda.NewSlice(3, size)
	}

	// pivot statistics: {systems with clamped pivot, clamped pivots, smallest relative pivot}
	stats := cuda.NewSlice(1, [3]int{3, 1, 1})
	hs := data.NewSlice(1, [3]int{3, 1, 1})
	hv := hs.Host()[0]
	hv[0], hv[1], hv[2] = 0, 0, 3e38
	data.Copy(stats, hs)

	for k := range pc.til {
		t := &pc.til[k]
		nT := t.nTiles[0] * t.nTiles[1] * t.nTiles[2]
		t.L = cuda.NewSlice(1, [3]int{nT * n * (bw + 1) * ncf, 1, 1})
		cuda.PrecondBlockFactor(t.L, d, m, Ms, pc.aex, pc.reg, mesh, tile, perm, bw, t.nTiles, t.off, pc.shift, kd, ncf, stats)
	}

	st := stats.HostCopy().Host()[0]
	stats.Free()
	if st[0] > 0 {
		util.Log(fmt.Sprintf("precond: WARNING: %d of %d tile systems are not positive definite (%d pivots clamped); block Jacobi may be ineffective there. Try a smaller MinimizerPrecondBlock or a larger MinimizerPrecondShift",
			int(st[0]), nSys, int(st[1])))
	}
	if PrecondCache {
		precondCache = pc
	}

	return pc
}

// Demag factor along c of a rectangular box with half-dimensions a x b x c (Aharoni, J. Appl. Phys. 83, 3432
// (1998)), with the logarithms written in a form that avoids cancellation for elongated boxes.
func aharoniF(a, b, c float64) float64 {
	s := math.Sqrt(a*a + b*b + c*c)
	rab := math.Sqrt(a*a + b*b)
	rbc := math.Sqrt(b*b + c*c)
	rac := math.Sqrt(a*a + c*c)
	t := (b*b-c*c)/(2*b*c)*(math.Log(b*b+c*c)-2*math.Log(s+a)) +
		(a*a-c*c)/(2*a*c)*(math.Log(a*a+c*c)-2*math.Log(s+b)) +
		b/(2*c)*(2*math.Log(rab+a)-2*math.Log(b)) +
		a/(2*c)*(2*math.Log(rab+b)-2*math.Log(a)) +
		c/(2*a)*(2*math.Log(c)-2*math.Log(rbc+b)) +
		c/(2*b)*(2*math.Log(c)-2*math.Log(rac+a)) +
		2*math.Atan(a*b/(c*s)) +
		(a*a*a+b*b*b-2*c*c*c)/(3*a*b*c) +
		(a*a+b*b-2*c*c)/(3*a*b*c)*s +
		c/(a*b)*(rac+rbc) -
		(rab*rab*rab+rbc*rbc*rbc+rac*rac*rac)/(3*a*b*c)
	return t / math.Pi
}

// Self-demag factors (Nx, Ny, Nz) of a cell of size dx x dy x dz. ok is false if the result fails the sum rule
// Nx+Ny+Nz = 1 (which would mean something is wrong with the cell size or the formula).
func demagSelfFactors(dx, dy, dz float64) (nx, ny, nz float64, ok bool) {
	a, b, c := dx/2, dy/2, dz/2
	if !(a > 0 && b > 0 && c > 0) {
		return 0, 0, 0, false
	}
	nx = aharoniF(b, c, a)
	ny = aharoniF(a, c, b)
	nz = aharoniF(a, b, c)
	ok = math.Abs(nx+ny+nz-1) < 1e-6 && nx >= 0 && ny >= 0 && nz >= 0
	return
}
