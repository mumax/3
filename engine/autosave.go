package engine

// Bookkeeping for auto-saving quantities at given intervals.

import (
	"fmt"
	"math"
)

var (
	output  = make(map[Quantity]*autosave) // when to save quantities
	autonum = make(map[string]int)         // auto number for out file
)

func init() {
	DeclFunc("AutoSave", AutoSave, "Auto save space-dependent quantity every period (s). See ExactOutputTimes.")
	DeclFunc("AutoSnapshot", AutoSnapshot, "Auto save image of quantity every period (s). See ExactOutputTimes.")
}

// Periodically called by run loop to save everything that's needed at this time.
func DoOutput() {
	for q, a := range output {
		if a.needSave() {
			a.save(q)
			a.count++
		}
	}
	if Table.needSave() {
		Table.Save()
	}
}

// Register quant to be auto-saved every period.
// period == 0 stops autosaving.
func AutoSave(q Quantity, period float64) {
	autoSave(q, period, Save)
}

// Register quant to be auto-saved as image, every period.
func AutoSnapshot(q Quantity, period float64) {
	autoSave(q, period, Snapshot)
}

// register save(q) to be called every period
func autoSave(q Quantity, period float64, save func(Quantity)) {
	if period == 0 {
		delete(output, q)
	} else {
		output[q] = &autosave{period, Time, -1, save} // init count to -1 allows save at t=0
	}
}

// generate auto file name based on save count and FilenameFormat. E.g.:
//
//	m000001.ovf
func autoFname(name string, format OutputFormat, num int) string {
	return fmt.Sprintf(OD()+FilenameFormat+"."+StringFromOutputFormat[format], name, num)
}

// keeps info needed to decide when a quantity needs to be periodically saved
type autosave struct {
	period float64        // How often to save
	start  float64        // Starting point
	count  int            // Number of times it has been autosaved
	save   func(Quantity) // called to do the actual save
}

// relative tolerance on output times: schedules that coincide up to rounding
// (e.g. 10*1e-12 vs 1e-11) count as the same time.
const outputTol = 1e-12

// time of the next scheduled save (count = -1 gives start, so there is a save at t = start)
func (a *autosave) next() float64 {
	return a.start + float64(a.count+1)*a.period
}

// earliest output time or Run end ahead of Time, +Inf if none.
// within a cluster of times equal up to rounding, returns the largest,
// so that all of them count as reached once Time is snapped to it.
func nextEventTime() float64 {
	var ev []float64
	if Time < alarm {
		ev = append(ev, alarm)
	}
	for _, a := range output {
		if a.period != 0 {
			ev = append(ev, a.next())
		}
	}
	if Table.period != 0 {
		ev = append(ev, Table.next())
	}
	lo := math.Inf(1)
	for _, e := range ev {
		if e > Time+outputTol*math.Abs(e) && e < lo {
			lo = e
		}
	}
	t := lo
	for _, e := range ev {
		if e > t && e <= lo+outputTol*math.Abs(lo) {
			t = e
		}
	}
	return t
}

// returns true when the time is right to save.
// uses the same expression as next(), so a Time snapped to next() always passes.
func (a *autosave) needSave() bool {
	n := a.next()
	return a.period != 0 && Time >= n-outputTol*math.Abs(n)
}
