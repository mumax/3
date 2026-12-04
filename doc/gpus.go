package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

type gpuBenchmark struct {
	Name       string           `json:"name"`
	Benchmarks []gpuMeasurement `json:"benchmarks"`
}

type gpuMeasurement struct {
	Cells      int64   `json:"cells"`
	Throughput float64 `json:"throughput"`
	StdDev     float64 `json:"stdDev"`
	Samples    int     `json:"samples"`
}

func generateGPUBenchmarkJSON(outputPath string) error {
	gpus, err := loadGPUBenchmarks("../bench/gpus.txt", "../bench/gpus")
	if err != nil {
		return err
	}

	if err := os.MkdirAll(filepath.Dir(outputPath), 0755); err != nil {
		return fmt.Errorf("create GPU benchmark output directory: %w", err)
	}
	output, err := os.Create(outputPath)
	if err != nil {
		return fmt.Errorf("create GPU benchmark data: %w", err)
	}
	defer output.Close()

	encoder := json.NewEncoder(output)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(gpus); err != nil {
		return fmt.Errorf("encode GPU benchmark data: %w", err)
	}
	return nil
}

func loadGPUBenchmarks(masterPath, detailDir string) ([]gpuBenchmark, error) {
	gpuByName := make(map[string]*gpuBenchmark)
	measurements := make(map[string]map[int64][]float64)

	master, err := os.ReadFile(masterPath)
	if err != nil {
		return nil, fmt.Errorf("read GPU benchmark list %q: %w", masterPath, err)
	}
	for lineNumber, line := range strings.Split(string(master), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		nameStart := strings.Index(line, `"`)
		nameEnd := strings.LastIndex(line, `"`)
		if nameStart < 0 || nameEnd <= nameStart {
			return nil, fmt.Errorf("%s:%d: missing GPU name", masterPath, lineNumber+1)
		}
		fields := strings.Fields(line[:nameStart])
		if len(fields) < 2 {
			return nil, fmt.Errorf("%s:%d: expected cell count and throughput", masterPath, lineNumber+1)
		}
		cells, throughput, err := parseMeasurement(fields[0], fields[1])
		if err != nil {
			return nil, fmt.Errorf("%s:%d: %w", masterPath, lineNumber+1, err)
		}
		name := line[nameStart+1 : nameEnd]
		ensureGPU(name, gpuByName, measurements)
		addMeasurement(name, cells, throughput, measurements)
	}

	files, err := os.ReadDir(detailDir)
	if err != nil {
		return nil, fmt.Errorf("read detailed GPU benchmarks %q: %w", detailDir, err)
	}
	for _, file := range files {
		if file.IsDir() || filepath.Ext(file.Name()) != ".txt" {
			continue
		}
		name := strings.TrimSuffix(file.Name(), filepath.Ext(file.Name()))
		path := filepath.Join(detailDir, file.Name())
		content, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("read detailed GPU benchmark %q: %w", path, err)
		}
		ensureGPU(name, gpuByName, measurements)
		for lineNumber, line := range strings.Split(string(content), "\n") {
			fields := strings.Fields(line)
			if len(fields) == 0 {
				continue
			}
			if len(fields) < 2 {
				return nil, fmt.Errorf("%s:%d: expected cell count and throughput", path, lineNumber+1)
			}
			cells, throughput, err := parseMeasurement(fields[0], fields[1])
			if err != nil {
				return nil, fmt.Errorf("%s:%d: %w", path, lineNumber+1, err)
			}
			addMeasurement(name, cells, throughput, measurements)
		}
	}

	result := make([]gpuBenchmark, 0, len(gpuByName))
	for key, gpu := range gpuByName {
		for cells, values := range measurements[key] {
			mean, stdDev := summarizeMeasurements(values)
			gpu.Benchmarks = append(gpu.Benchmarks, gpuMeasurement{
				Cells:      cells,
				Throughput: mean,
				StdDev:     stdDev,
				Samples:    len(values),
			})
		}
		sort.Slice(gpu.Benchmarks, func(i, j int) bool {
			return gpu.Benchmarks[i].Cells < gpu.Benchmarks[j].Cells
		})
		result = append(result, *gpu)
	}
	sort.Slice(result, func(i, j int) bool {
		return strings.ToLower(result[i].Name) < strings.ToLower(result[j].Name)
	})
	return result, nil
}

func ensureGPU(name string, gpus map[string]*gpuBenchmark, measurements map[string]map[int64][]float64) {
	key := strings.ToLower(name)
	if _, exists := gpus[key]; !exists {
		gpu := &gpuBenchmark{Name: name}
		gpus[key] = gpu
	}
	if measurements[key] == nil {
		measurements[key] = make(map[int64][]float64)
	}
}

func addMeasurement(name string, cells int64, throughput float64, measurements map[string]map[int64][]float64) {
	key := strings.ToLower(name)
	measurements[key][cells] = append(measurements[key][cells], throughput)
}

func summarizeMeasurements(values []float64) (float64, float64) {
	mean := 0.0
	for _, value := range values {
		mean += value
	}
	mean /= float64(len(values))

	if len(values) < 2 {
		return mean, 0
	}
	sumSquaredDeviations := 0.0
	for _, value := range values {
		difference := value - mean
		sumSquaredDeviations += difference * difference
	}
	return mean, math.Sqrt(sumSquaredDeviations / float64(len(values)-1))
}

func parseMeasurement(cellsText, throughputText string) (int64, float64, error) {
	cellsValue, err := strconv.ParseFloat(cellsText, 64)
	if err != nil || math.IsNaN(cellsValue) || math.IsInf(cellsValue, 0) || cellsValue <= 0 {
		return 0, 0, fmt.Errorf("invalid cell count %q", cellsText)
	}
	throughput, err := strconv.ParseFloat(throughputText, 64)
	if err != nil || math.IsNaN(throughput) || math.IsInf(throughput, 0) || throughput <= 0 {
		return 0, 0, fmt.Errorf("invalid throughput %q", throughputText)
	}
	return int64(math.Round(cellsValue)), throughput, nil
}
