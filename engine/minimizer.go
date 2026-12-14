package engine

// Minimize follows the steepest descent method as per Exl et al., JAP 115, 17D118 (2014).
// Optionally uses a preconditioner P (see precond.go: point or block Jacobi):
//   search direction  t~ = P t           (t = torque, tangent to m, so t~ stays tangent)
//   BB1 step:         h = (s . P^-1 s) / (s . y)
//   BB2 step:         h = (s . y) / (y . P y)
// where s = m_new - m_old and y = (grad_new - grad_old) = k_old - k_new  (raw, unpreconditioned torques).
// The BB1 numerator s.P^-1 s is evaluated as h*(s.k_old): the step that was taken is s ~ h P k_old, so
// P^-1 s ~ h k_old. That needs no P^-1 and is consistent for any P (block, overlapping tilings, multiplicative).
// With MinimizerWeightedBB every dot product a.b is replaced by sum_i Ms_i a_i.b_i, which is the
// energy-metric version of the same formulas (identical if Ms is uniform; also applies with P = 1).

import (
	"math"
	"sort"
	"time"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
)

var (
	DmSamples             int     = 10    // number of dm to keep for convergence check
	StopMaxDm             float64 = 1e-6  // stop minimizer if sampled dm is smaller than this
	MinimizeWallClockTime float64 = -1.0  // wall-clock time limit for minimization
	MinimizeConverged     bool            // true if minimize converged, and false if the maximum wall-clock time is reached
	MinimizePrecond       bool    = false // use a preconditioner in Minimize (see MinimizerPrecondBlock etc. in precond.go)
	MinimizeWeightedBB    bool    = true  // weight the Barzilai-Borwein dot products by Ms (only matters if Ms varies)
	MinimizeBBSafeguard   bool    = false // if the Barzilai-Borwein step size is not positive and finite, keep the previous one
	MinimizeBBNegAbs      bool    = false // if the BB step size is negative, use its absolute value (downhill step; the trust region bounds it)
	MinimizeBBNegMax      bool    = false // if the BB step is not positive (negative curvature): next step goes to the trust-region boundary along the descent direction (needs MinimizerMaxStep > 0)
	MinimizeBBGuard       bool    = false // guard against pathological negative BB steps (too large or too frequent), relative to the solver's own step history
	MinimizeBBGuardAbs    bool    = false // guard: replace a rejected negative step by |h| (curvature-scaled, downhill) instead of the typical positive step
	MinimizeBBNegScale    float64 = 10    // guard: a negative step is only used if |h| <= scale * (median of the recent positive BB steps); <= 0 disables this test
	MinimizeBBNegBudget   int     = 2     // guard: at most this many negative steps are used within the last MinimizerBBNegWindow steps; < 0 disables this test
	MinimizeBBNegWindow   int     = 50    // guard: window length (steps) of the negative-step budget
	MinimizeMaxStep       float64 = 0     // if > 0: limit |h|*max|direction| (about the largest rotation per step, in radians) to this value
)

func init() {
	DeclFunc("Minimize", Minimize, "Use steepest conjugate gradient method to minimize the total energy. Returns true if convergence is reached, or false if the wall-clock time limit is exceeded. The wall-clock time limit is disabled by default.")
	DeclVar("MinimizerStop", &StopMaxDm, "Stopping max dM for Minimize")
	DeclVar("MinimizerSamples", &DmSamples, "Number of max dM to collect for Minimize convergence check.")
	DeclVar("MinimizeWallClockTime", &MinimizeWallClockTime, "Wall-clock time limit (seconds) for Minimize that will interrupt the minimization if exceeded. Set to -1 (default) to disable. An interrupted minimization does not guarantee a correct solution.")
	DeclVar("MinimizerPrecond", &MinimizePrecond, "Use a preconditioner in Minimize: point Jacobi by default, block Jacobi with MinimizerPrecondBlock >= 2 (default false)")
	DeclVar("MinimizerWeightedBB", &MinimizeWeightedBB, "Weight the Barzilai-Borwein dot products by Ms, i.e. use the energy metric (default true). No effect if Ms is uniform.")
	DeclVar("MinimizerBBSafeguard", &MinimizeBBSafeguard, "Keep the previous step size when the Barzilai-Borwein step is not positive and finite (default false)")
	DeclVar("MinimizerBBNegAbs", &MinimizeBBNegAbs, "Replace a negative Barzilai-Borwein step by its absolute value, so negative curvature gives a (large, trust-region-limited) downhill step instead of an uphill one (default false). Use with MinimizerMaxStep > 0.")
	DeclVar("MinimizerBBNegMax", &MinimizeBBNegMax, "If the Barzilai-Borwein step is not positive (negative curvature along the step), take a step to the trust-region boundary MinimizerMaxStep along the descent direction instead. Needs MinimizerMaxStep > 0; takes priority over MinimizerBBNegAbs (default false)")
	DeclVar("MinimizerBBGuard", &MinimizeBBGuard, "Guard against pathological negative Barzilai-Borwein steps: a negative step is kept only if it is not much larger than the recent typical positive step (MinimizerBBNegScale) and if fewer than MinimizerBBNegBudget negative steps were used in the last MinimizerBBNegWindow steps. A rejected negative step is replaced by the typical positive step. Isolated, moderate negative steps are left alone (default false)")
	DeclVar("MinimizerBBGuardAbs", &MinimizeBBGuardAbs, "MinimizerBBGuard: replace a rejected negative step by its absolute value instead of by the typical positive step (default false)")
	DeclVar("MinimizerBBNegScale", &MinimizeBBNegScale, "MinimizerBBGuard: a negative step is used only if |h| <= scale * median(recent positive steps) (default 10; <= 0 disables the test)")
	DeclVar("MinimizerBBNegBudget", &MinimizeBBNegBudget, "MinimizerBBGuard: maximum number of negative steps used within the last MinimizerBBNegWindow steps (default 2; < 0 disables the test)")
	DeclVar("MinimizerBBNegWindow", &MinimizeBBNegWindow, "MinimizerBBGuard: window length in steps for MinimizerBBNegBudget (default 50)")
	DeclVar("MinimizerMaxStep", &MinimizeMaxStep, "If > 0, limit the step so that |h|*max|direction| (about the largest rotation angle per step in radians) does not exceed this value; the sign of h is kept (default 0 = off)")
}

// fixed length FIFO. Items can be added but not removed
type fifoRing struct {
	count int
	tail  int // index to put next item. Will loop to 0 after exceeding length
	data  []float64
}

func FifoRing(length int) fifoRing {
	return fifoRing{data: make([]float64, length)}
}

func (r *fifoRing) Add(item float64) {
	r.data[r.tail] = item
	r.count++
	r.tail = (r.tail + 1) % len(r.data)
	if r.count > len(r.data) {
		r.count = len(r.data)
	}
}

func (r *fifoRing) Max() float64 {
	max := r.data[0]
	for i := 1; i < r.count; i++ {
		if r.data[i] > max {
			max = r.data[i]
		}
	}
	return max
}

type Minimizer struct {
	k        *data.Slice // raw (unpreconditioned) torque saved to calculate time step
	lastDm   fifoRing
	h        float32
	pc       *precond    // preconditioner (point or block Jacobi). nil = disabled
	ms       cuda.MSlice // Ms, for the weighted BB dot products
	weighted bool        // use Ms-weighted dot products in the BB step size
	hHist    []float32   // recent positive BB step sizes (MinimizerBBGuard)
	negRing  []bool      // for the last MinimizerBBNegWindow steps: was the step used negative?
	negPos   int
	negCnt   int  // negative steps used within the window
	negMax   bool // next step goes to the trust-region boundary (MinimizerBBNegMax)
}

// Median of the recent positive BB step sizes: the solver's own typical step scale (0 if there is none yet).
func (mini *Minimizer) hTypical() float32 {
	n := len(mini.hHist)
	if n == 0 {
		return 0
	}
	c := make([]float32, n)
	copy(c, mini.hHist)
	sort.Slice(c, func(i, j int) bool { return c[i] < c[j] })
	return c[n/2]
}

// MinimizerBBGuard: replace a pathological negative BB step by the typical positive step. Pathological means
// much larger than the recent typical step (|h| > MinimizerBBNegScale * typical), non-finite, or one more negative
// step than the budget allows within the recent window. Isolated moderate negative steps are kept. Everything is
// relative to the solver's own step history, so there is no absolute step-size scale to tune per problem.
func (mini *Minimizer) guardNegative(hPrev float32) {
	if !MinimizeBBGuard {
		return
	}
	h := mini.h
	nonFinite := h != h || math.IsInf(float64(h), 0)
	neg := h < 0 || nonFinite
	if neg {
		ref := mini.hTypical()
		tooBig := nonFinite || (MinimizeBBNegScale > 0 && ref > 0 && -float64(h) > MinimizeBBNegScale*float64(ref))
		tooMany := MinimizeBBNegBudget >= 0 && mini.negCnt >= MinimizeBBNegBudget
		if tooBig || tooMany {
			rep := ref
			if (MinimizeBBGuardAbs || ref <= 0) && !nonFinite {
				rep = -h // curvature-scaled; also used when there is no step history yet (a tiny fixed step could fake convergence)
			}
			if rep <= 0 {
				rep = hPrev
			}
			if rep <= 0 {
				rep = 1e-4
			}
			mini.h = rep
			neg = false
		}
	}
	// window of negative steps actually used
	w := MinimizeBBNegWindow
	if w < 1 {
		w = 1
	}
	if len(mini.negRing) != w {
		mini.negRing = make([]bool, w)
		mini.negPos = 0
		mini.negCnt = 0
	}
	if mini.negRing[mini.negPos] {
		mini.negCnt--
	}
	mini.negRing[mini.negPos] = neg
	if neg {
		mini.negCnt++
	}
	mini.negPos = (mini.negPos + 1) % w
}

// Records the raw BB step size for the typical-step history (MinimizerBBGuard).
func (mini *Minimizer) noteStep(hRaw float32) {
	if hRaw > 0 && !math.IsInf(float64(hRaw), 0) {
		mini.hHist = append(mini.hHist, hRaw)
		if len(mini.hHist) > 16 {
			mini.hHist = mini.hHist[1:]
		}
	}
}

func (mini *Minimizer) Step() {
	m := M.Buffer()
	size := m.Size()

	if mini.k == nil {
		mini.k = cuda.Buffer(3, size)
		torqueFn(mini.k)
	}

	k := mini.k
	h := mini.h

	// save original magnetization
	m0 := cuda.Buffer(3, size)
	defer cuda.Recycle(m0)
	data.Copy(m0, m)

	// search direction: raw torque, or preconditioned torque
	dir := k
	if mini.pc != nil {
		dir = cuda.Buffer(3, size)
		defer cuda.Recycle(dir)
		mini.pc.apply(dir, k, m, true)
	}

	// negative curvature on the previous step (MinimizerBBNegMax): go to the trust-region boundary
	if mini.negMax {
		if dmax := cuda.MaxVecNorm(dir); dmax > 0 {
			h = float32(MinimizeMaxStep / dmax)
		}
		mini.negMax = false
	}

	// optional trust region: limit the rotation per step (|h|*|dir| is about the rotation angle in radians).
	// The sign of h is kept, so negative BB steps (escape from a saddle) still work, but their size is bounded.
	if MinimizeMaxStep > 0 {
		if dmax := cuda.MaxVecNorm(dir); dmax > 0 && math.Abs(float64(h))*dmax > MinimizeMaxStep {
			h = float32(math.Copysign(MinimizeMaxStep/dmax, float64(h)))
		}
	}

	// make descent
	cuda.Minimize(m, m0, dir, h)

	// calculate new torque for next step
	k0 := cuda.Buffer(3, size)
	defer cuda.Recycle(k0)
	data.Copy(k0, k)
	torqueFn(k)
	setMaxTorque(k) // report to user

	// just to make the following readable. k0 keeps the old torque (needed for the BB1 numerator).
	dm := m0
	dk := cuda.Buffer(3, size)
	defer cuda.Recycle(dk)

	// calculate step difference of m and k
	cuda.Madd2(dm, m, m0, 1., -1.)
	cuda.Madd2(dk, k, k0, -1., 1.) // reversed due to LLNoPrecess sign

	// get maxdiff and add to list
	max_dm := cuda.MaxVecNorm(dm)
	mini.lastDm.Add(max_dm)
	setLastErr(mini.lastDm.Max()) // report maxDm to user as LastErr

	// adjust next time step
	// dot(a, b) = sum_i a_i.b_i, or sum_i Ms_i a_i.b_i with MinimizerWeightedBB (energy metric)
	var wbuf *data.Slice
	if mini.weighted {
		wbuf = cuda.Buffer(3, size)
		defer cuda.Recycle(wbuf)
	}
	dot := func(a, b *data.Slice) float32 {
		if wbuf == nil {
			return cuda.Dot(a, b)
		}
		cuda.PrecondMsMul(wbuf, a, mini.ms)
		return cuda.Dot(wbuf, b)
	}

	bb1 := NSteps%2 == 0 // BB1 (numerator s.P^-1 s) on even steps, BB2 (numerator s.y) on odd steps
	var nom, div float32
	if mini.pc == nil {
		if bb1 {
			nom = dot(dm, dm)
			div = dot(dm, dk)
		} else {
			nom = dot(dm, dk)
			div = dot(dk, dk)
		}
	} else if bb1 {
		// s.P^-1 s = h*(s.k_old), because the step taken was s ~ h P k_old (h is the step actually used,
		// possibly capped). No P^-1 needed, and consistent for any P.
		nom = h * dot(dm, k0)
		div = dot(dm, dk)
	} else {
		tmp := cuda.Buffer(3, size)
		defer cuda.Recycle(tmp)
		mini.pc.apply(tmp, dk, m, false) // P y
		nom = dot(dm, dk)
		div = dot(dk, tmp)
	}

	hPrev := h
	if div != 0. {
		mini.h = nom / div
	} else { // in case of division by zero
		mini.h = 1e-4
	}
	hRaw := mini.h // the raw BB estimate, before any safeguard changes it
	if mini.h <= 0 || mini.h != mini.h || math.IsInf(float64(mini.h), 0) {
		// negative curvature along the step (or a breakdown of the formula)
		if MinimizeBBSafeguard {
			mini.h = hPrev
		} else if MinimizeBBNegMax && MinimizeMaxStep > 0 {
			mini.negMax = true // the step size itself is set at the start of the next Step()
			mini.h = hPrev
		} else if MinimizeBBNegAbs && mini.h < 0 {
			mini.h = -mini.h // negative curvature: step downhill instead (bounded by MinimizerMaxStep)
		}
	}

	mini.guardNegative(hPrev)
	mini.noteStep(hRaw)

	M.normalize()

	// as a convention, time does not advance during relax
	NSteps++
}

func (mini *Minimizer) Free() {
	if mini.k != nil {
		mini.k.Free()
		mini.k = nil
	}
	// NOTE: the preconditioner (mini.pc) is deliberately NOT freed here. RunWhile() calls stepper.Free()
	// before the first step ("start from a clean state"), which would discard the
	// preconditioner. They are freed by Minimize() after the run instead.
}

// helper function that returns false if the wall clock time limit is exceeded. If the wall-clock time is negative, this function always returns true.
func WallclockTimer(start time.Time, WallClockTime float64) bool {
	if WallClockTime < 0 {
		return true
	}
	if WallClockTime == 0 {
		return false
	}
	return time.Since(start) < time.Duration(WallClockTime*float64(time.Second))
}

func Minimize() bool {

	// if wall-clock time is zero, skip minimization entirely (zero steps), and don't change any settings
	MinimizeConverged = false
	TimerStart := time.Now()
	if MinimizeWallClockTime == 0 {
		MinimizeConverged = false
		return MinimizeConverged
	}

	Refer("exl2014")
	SanityCheck()
	// Save the settings we are changing...
	prevType := solvertype
	prevFixDt := FixDt
	prevPrecess := Precess
	t0 := Time

	relaxing = true // disable temperature noise

	// ...to restore them later
	defer func() {
		SetSolver(prevType)
		FixDt = prevFixDt
		Precess = prevPrecess
		Time = t0

		relaxing = false
	}()

	Precess = false // disable precession for torque calculation
	// remove previous stepper
	if stepper != nil {
		stepper.Free()
	}

	// set stepper to the minimizer
	mini := Minimizer{
		h:      1e-4,
		k:      nil,
		lastDm: FifoRing(DmSamples)}
	if MinimizePrecond {
		// built once per Minimize() call: parameters/geometry may have changed since the last call
		mini.pc = buildPrecond(M.Buffer().Size())
		defer releasePrecond(mini.pc)
	}
	if MinimizeWeightedBB {
		ms := Msat.MSlice()
		if ms.DevPtr(0) == nil {
			ms.Recycle() // uniform Ms: the weights cancel in every BB formula
		} else {
			mini.ms, mini.weighted = ms, true
			defer ms.Recycle()
		}
	}
	stepper = &mini

	cond := func() bool {
		return (mini.lastDm.count < DmSamples || mini.lastDm.Max() > StopMaxDm) && WallclockTimer(TimerStart, MinimizeWallClockTime)
	}

	RunWhile(cond)
	pause = true
	// if the loop ended because of convergence, then MinimizeConverged is true. If the loop ended because of wall-clock time, then MinimizeConverged is false.
	MinimizeConverged = !(mini.lastDm.count < DmSamples || mini.lastDm.Max() > StopMaxDm)
	stepper.Free()
	return MinimizeConverged
}
