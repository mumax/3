package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestLoadGPUBenchmarksCombinesSources(t *testing.T) {
	dir := t.TempDir()
	detailDir := filepath.Join(dir, "gpus")
	if err := os.Mkdir(detailDir, 0755); err != nil {
		t.Fatal(err)
	}
	masterPath := filepath.Join(dir, "gpus.txt")
	master := "4194304 1000 1.0 \"Test GPU\"\n"
	if err := os.WriteFile(masterPath, []byte(master), 0600); err != nil {
		t.Fatal(err)
	}
	detail := "1024 20 1.0\n1024 22 1.0\n4194304 900 1.0\n4194304 920 1.0\n"
	if err := os.WriteFile(filepath.Join(detailDir, "Test GPU.txt"), []byte(detail), 0600); err != nil {
		t.Fatal(err)
	}
	unlisted := "1024 10 1.0\n1024 12 1.0\n"
	if err := os.WriteFile(filepath.Join(detailDir, "Detailed Only.txt"), []byte(unlisted), 0600); err != nil {
		t.Fatal(err)
	}

	gpus, err := loadGPUBenchmarks(masterPath, detailDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 2 {
		t.Fatalf("got %d GPUs, want 2", len(gpus))
	}
	if gpus[1].Name != "Test GPU" {
		t.Fatalf("got GPU %q, want Test GPU", gpus[1].Name)
	}
	if len(gpus[1].Benchmarks) != 2 {
		t.Fatalf("got %d size summaries, want 2", len(gpus[1].Benchmarks))
	}
	if got := gpus[1].Benchmarks[0].Throughput; got != 21 {
		t.Fatalf("repeated benchmark mean = %g, want 21", got)
	}
	if got := gpus[1].Benchmarks[0].StdDev; got < 1.4142 || got > 1.4143 {
		t.Fatalf("repeated benchmark sample standard deviation = %g, want sqrt(2)", got)
	}
	if got := gpus[1].Benchmarks[0].Samples; got != 2 {
		t.Fatalf("repeated benchmark sample count = %d, want 2", got)
	}
	if got := gpus[1].Benchmarks[1].Throughput; got != 940 {
		t.Fatalf("combined benchmark mean = %g, want 940", got)
	}
	if got := gpus[1].Benchmarks[1].Samples; got != 3 {
		t.Fatalf("combined benchmark sample count = %d, want 3", got)
	}
	if got := gpus[1].Benchmarks[1].StdDev; got < 52.9150 || got > 52.9151 {
		t.Fatalf("combined benchmark sample standard deviation = %g, want sqrt(2800)", got)
	}
}

func TestLoadRepositoryGPUBenchmarks(t *testing.T) {
	outputPath := filepath.Join(t.TempDir(), "site", "gpus.json")
	if err := generateGPUBenchmarkJSON(outputPath); err != nil {
		t.Fatal(err)
	}
	content, err := os.ReadFile(outputPath)
	if err != nil {
		t.Fatal(err)
	}
	var gpus []gpuBenchmark
	if err := json.Unmarshal(content, &gpus); err != nil {
		t.Fatal(err)
	}
	if len(gpus) == 0 {
		t.Fatal("no GPU benchmarks generated")
	}
	foundH100 := false
	foundRepeatedA40 := false
	for _, gpu := range gpus {
		if gpu.Name == "H100" && len(gpu.Benchmarks) > 1 {
			foundH100 = true
		}
		if gpu.Name == "A40" {
			for _, measurement := range gpu.Benchmarks {
				if measurement.Cells == 1024 && measurement.Samples >= 2 && measurement.StdDev > 0 {
					foundRepeatedA40 = true
				}
			}
		}
	}
	if !foundH100 {
		t.Fatal("expected detailed H100 measurements combined with the master benchmark")
	}
	if !foundRepeatedA40 {
		t.Fatal("expected repeated A40 measurements to produce a standard deviation")
	}
}
