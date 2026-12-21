//go:build ignore
// +build ignore

// ExactOutputTimes: for each supported solver (5, 3, 6) at Temp = 0, the same
// run is done twice from the same start, with the flag off and on. Compared:
//   - output times: on = exact multiples of the period, off = jittered
//   - number of table rows and m files: the same, none missing
//   - final m: the same up to solver accuracy
//   - steps: on takes at most one extra step per output time

package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/mumax/3/data"
	. "github.com/mumax/3/engine"
	"github.com/mumax/3/oommf"
)

const (
	tablePeriod = 7.3e-12 // deliberately not commensurate with the steps or the run length
	mPeriod     = 2.5e-11
	runTime     = 4e-10 // 16 m periods: the Run end coincides with the last m save
	nTable      = 55    // floor(runTime/tablePeriod) + 1
	nFiles      = 17    // t = 0 ... runTime
	tol         = 1e-12 // relative, as outputTol in engine/autosave.go
	mTol        = 1e-3  // flag off vs on: same physics, different steps (as TOL in standardproblem4.go)
)

type result struct {
	steps int
	m     data.Vector
}

func main() {
	defer InitAndClose()()

	SetGridSize(64, 64, 1)
	SetCellSize(4e-9, 4e-9, 4e-9)
	Msat.Set(8e5)
	Aex.Set(13e-12)
	Alpha.Set(0.02)
	B_ext.Set(Vector(0, 0, 0.1))

	// no outputs during relax, so time must not move (before any autosave is registered)
	ExactOutputTimes = true
	M.Set(Uniform(1, 0.1, 0))
	Relax()
	Expect("t after relax", Time, 0, 0)

	solvers := []int{DORMANDPRINCE, BOGACKISHAMPINE, FEHLBERG}
	var res []result // per solver: flag off, then flag on
	for _, s := range solvers {
		res = append(res, runCase(s, false), runCase(s, true))
	}

	// read back what was written: one run per segment, each starting at t = 0
	Eval("Flush()")
	Table.Flush()
	table, files := split(tableTimes()), split(ovfTimes())
	Expect("runs in table", float64(len(table)), float64(len(res)), 0)
	Expect("runs in m files", float64(len(files)), float64(len(res)), 0)

	for i, s := range solvers {
		off, on := 2*i, 2*i+1
		name := fmt.Sprint("solver ", s, ": ")

		// on: every output exactly on its slot, none missing
		Expect(name+"on: table rows", float64(len(table[on])), nTable, 0)
		Expect(name+"on: m files", float64(len(files[on])), nFiles, 0)
		Expect(name+"on: worst table time error", worstErr(table[on], tablePeriod), 0, tol)
		Expect(name+"on: worst m file time error", worstErr(files[on], mPeriod), 0, tol)

		// off: the same outputs, but at the first step after each slot
		Expect(name+"off: table rows", float64(len(table[off])), nTable, 0)
		Expect(name+"off: m files", float64(len(files[off])), nFiles, 0)
		for _, o := range []struct {
			what   string
			times  [][]float64
			period float64
		}{{"table", table, tablePeriod}, {"m files", files, mPeriod}} {
			jOff, jOn := measure(o.times[off], o.period, res[off].steps), measure(o.times[on], o.period, res[on].steps)
			LogOut(fmt.Sprint(name, o.what, " time offset from k*period: off ", jOff, "; on ", jOn))
			if o.what == "table" && jOff.exact == jOff.n { // only reached if it fails
				ExpectB(name+"off: table times jitter (otherwise this test can't tell on from off)", false, true)
			}
		}

		// same physics, at most one extra step per output time
		ExpectV(name+"final m, on vs off", res[on].m, res[off].m, mTol)
		extra := res[on].steps - res[off].steps
		ExpectB(fmt.Sprint(name, "extra steps (", extra, ") at most one per output (", nTable+nFiles, ")"),
			extra <= nTable+nFiles, true)

		LogOut(fmt.Sprintf("%vsteps off %v, on %v (%+.1f%%); |m on - m off| %.1e",
			name, res[off].steps, res[on].steps, 100*float64(extra)/float64(res[off].steps),
			res[on].m.Sub(res[off].m).Len()))
	}
}

// Offsets t_k - k*period of the outputs after t = 0 (which is always exact).
// dt is the run's mean step, runTime/steps, to show offsets in steps.
type jitter struct {
	mean, rms, max, dt float64
	exact, n           int
}

func measure(times []float64, period float64, steps int) jitter {
	j := jitter{dt: runTime / float64(steps)}
	for k := 1; k < len(times); k++ {
		want := float64(k) * period
		d := times[k] - want
		if math.Abs(d) <= tol*want {
			j.exact++
		}
		j.mean += d
		j.rms += d * d
		j.max = math.Max(j.max, math.Abs(d))
		j.n++
	}
	if j.n > 0 {
		j.mean /= float64(j.n)
		j.rms = math.Sqrt(j.rms / float64(j.n))
	}
	return j
}

func (j jitter) String() string {
	return fmt.Sprintf("mean %.2e s (%.2f steps), rms %.2e s, max %.2e s (%.2f steps), %v/%v exact",
		j.mean, j.mean/j.dt, j.rms, j.max, j.max/j.dt, j.exact, j.n)
}

// One run of runTime from the same start, with outputs restarted at t = 0.
func runCase(solver int, exact bool) result {
	ExactOutputTimes = exact
	Time = 0
	M.Set(Uniform(1, 0.1, 0))
	SetSolver(solver) // fresh stepper
	Dt_si = 1e-15     // as at startup, so both runs start alike
	TableAutoSave(tablePeriod)
	AutoSave(&M, mPeriod)
	n0 := NSteps
	Run(runTime)
	Expect(fmt.Sprint("solver ", solver, ", exact ", exact, ": t at Run end"), Time, runTime, tol*runTime)
	return result{NSteps - n0, M.Average()}
}

// worst relative deviation of output #k from k*period
func worstErr(times []float64, period float64) float64 {
	worst := 0.0
	for k, t := range times {
		want := float64(k) * period
		worst = math.Max(worst, math.Abs(t-want)/math.Max(want, period))
	}
	return worst
}

// split output times into runs; every run starts with a save at t = 0
func split(times []float64) [][]float64 {
	var runs [][]float64
	for _, t := range times {
		if t == 0 {
			runs = append(runs, nil)
		}
		if len(runs) == 0 {
			panic(fmt.Sprint("first output at t = ", t, ", want 0"))
		}
		runs[len(runs)-1] = append(runs[len(runs)-1], t)
	}
	return runs
}

func tableTimes() []float64 {
	f, err := os.Open(filepath.Join(OD(), "table.txt"))
	if err != nil {
		panic(err)
	}
	defer f.Close()
	var times []float64
	for s := bufio.NewScanner(f); s.Scan(); {
		if line := s.Text(); line != "" && !strings.HasPrefix(line, "#") {
			times = append(times, parse(strings.Fields(line)[0]))
		}
	}
	return times
}

func ovfTimes() []float64 {
	files, err := filepath.Glob(filepath.Join(OD(), "m*.ovf")) // sorted: m000000.ovf, m000001.ovf, ...
	if err != nil {
		panic(err)
	}
	var times []float64
	for _, fname := range files {
		_, meta, err := oommf.ReadFile(fname)
		if err != nil {
			panic(err)
		}
		times = append(times, meta.Time)
	}
	return times
}

func parse(s string) float64 {
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		panic(err)
	}
	return v
}
