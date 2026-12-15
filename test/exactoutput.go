//go:build ignore
// +build ignore

// ExactOutputTimes: with the supported solvers (3, 5, 6) at Temp = 0,
// table rows and autosaved files land on exact multiples of their period,
// with no slot missing.

package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	. "github.com/mumax/3/engine"
	"github.com/mumax/3/oommf"
)

const (
	tablePeriod = 7.3e-12 // deliberately not commensurate with the steps or the run lengths
	mPeriod     = 2.5e-11
	tol         = 1e-12 // relative, as outputTol in engine/autosave.go
)

func main() {
	defer InitAndClose()()

	SetGridSize(64, 64, 1)
	SetCellSize(4e-9, 4e-9, 4e-9)
	Msat.Set(8e5)
	Aex.Set(13e-12)
	Alpha.Set(0.02)
	M.Set(Uniform(1, 0.1, 0))
	B_ext.Set(Vector(0, 0, 0.1))

	ExactOutputTimes = true
	TableAutoSave(tablePeriod)
	AutoSave(&M, mPeriod)

	Relax() // no outputs during relax, time must not move
	Expect("t after relax", Time, 0, 0)

	Run(1e-9) // default solver (5): Run end coincides with the last m save
	Expect("t", Time, 1e-9, 1e-21)

	SetSolver(3)
	Run(2e-10)
	Expect("t", Time, 1.2e-9, 1e-21)

	SetSolver(6)
	Run(2e-10)
	Expect("t", Time, 1.4e-9, 1e-21)

	// read back what was written
	Eval("Flush()")
	Table.Flush()
	checkTimes("table row", tableTimes(), tablePeriod, 192) // floor(1.4e-9/7.3e-12) + 1
	checkTimes("m file", ovfTimes(), mPeriod, 57)           // t = 0 ... 1.4e-9
}

// output #k must be at k*period, and there must be n outputs.
func checkTimes(name string, times []float64, period float64, n int) {
	for k, t := range times {
		want := float64(k) * period
		if maxErr := tol * math.Max(want, period); math.Abs(t-want) > maxErr {
			Expect(fmt.Sprint(name, " ", k, " time"), t, want, maxErr) // fails
		}
	}
	Expect(name+"s", float64(len(times)), float64(n), 0)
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
