(() => {
	"use strict";

	const status = document.getElementById("gpu-benchmark-status");
	const sizeSlider = document.getElementById("gpu-size");
	const sizeLabel = document.getElementById("gpu-size-label");
	const sizeSliderWhole = document.getElementById("gpu-size-control");
	const compareButton = document.getElementById("compare-gpus");
	const sizeView = document.getElementById("gpu-size-view");
	const comparisonView = document.getElementById("gpu-comparison-view");
	const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });

	try {
		const data = JSON.parse(document.getElementById("gpu-benchmark-data").textContent);
		renderBenchmark(data);
	} catch (error) {
		status.textContent = `Unable to load the GPU benchmark: ${error.message}`;
	}

	function renderBenchmark(gpus) {
		const sizes = [...new Set(gpus.flatMap((gpu) => gpu.benchmarks.map((point) => point.cells)))]
			.sort((a, b) => a - b);
		if (!sizes.length || !gpus.length) {
			throw new Error("No GPU benchmark measurements are available");
		}

		const initialIndex = Math.max(0, sizes.indexOf(4194304));
		sizeSlider.max = String(sizes.length - 1);
		sizeSlider.value = String(initialIndex);

		const selectedGPUs = new Set();
		const selectedColors = new Map();
		let sizeMeasurements = [];
		let comparing = false;
		let dragPointerId = null;
		let dragSelection = false;
		let visitedGPUs = new Set();
		const errorBarsPlugin = {
			id: "gpuErrorBars",
			afterDatasetsDraw(chart) {
				const dataset = chart.data.datasets[0];
				if (!dataset || !dataset.errorBars) {
					return;
				}

				const { ctx } = chart;
				ctx.save();
				ctx.strokeStyle = "#222";
				ctx.lineWidth = 1;
				chart.getDatasetMeta(0).data.forEach((bar, index) => {
					const error = dataset.errorBars[index];
					if (!error) {
						return;
					}
					const mean = dataset.data[index];
					const x = bar.getProps(["x"], true).x;
					const top = chart.scales.y.getPixelForValue(mean + error);
					const bottom = chart.scales.y.getPixelForValue(Math.max(0, mean - error));
					ctx.beginPath();
					ctx.moveTo(x, top);
					ctx.lineTo(x, bottom);
					ctx.moveTo(x - 4, top);
					ctx.lineTo(x + 4, top);
					ctx.moveTo(x - 4, bottom);
					ctx.lineTo(x + 4, bottom);
					ctx.stroke();
				});
				ctx.restore();
			},
		};

		const lineChart = new Chart(document.getElementById("gpu-comparison-chart"), {
			type: "line",
			data: { labels: sizes.map(gridSizeLabel), datasets: [] },
			options: {
				maintainAspectRatio: false,
				animation: false,
				scales: {
					x: {
						type: "category",
						title: { display: true, text: "System size" },
					},
					y: {
						beginAtZero: true,
						title: { display: true, text: "Throughput (million cells/s)" },
						ticks: { callback: (value) => numberFormat.format(value) },
					},
				},
				plugins: {
					legend: {
						labels: {
							filter: (item, data) => !data.datasets[item.datasetIndex].hideLegend,
						},
					},
					tooltip: {
						filter: (item) => !lineChart.data.datasets[item.datasetIndex].hideLegend,
						callbacks: {
							title: (items) => {if (items.length > 0) {items[0].dataset.label} else {undefined}},
							label: (item) => {
								const gpu = gpus.find((candidate) => candidate.name === item.dataset.label);
								const measurement = gpu && benchmarkAt(gpu, sizes[item.dataIndex]);
								return measurementLabel(item.dataset.label, measurement);
							},
						},
					},
				},
			},
		});
		const sizeCanvas = document.getElementById("gpu-size-chart");
		const sizeChart = new Chart(sizeCanvas, {
			type: "bar",
			data: { labels: [], datasets: [] },
			plugins: [errorBarsPlugin],
			defaults: {
				font: { family: "DejaVu Sans, sans-serif", size: 12 }
			},
			options: {
				maintainAspectRatio: false,
				animation: false,
				scales: {
					x: {
						ticks: {
							autoSkip: false,
							maxRotation: 90,
							minRotation: 90,
							font: { family: "DejaVu Sans, sans-serif", size: 12 },
						},
					},
					y: {
						beginAtZero: true,
						title: { display: true, text: "Throughput (million cells/s)" },
						ticks: { callback: (value) => numberFormat.format(value) },
					},
				},
				plugins: {
					legend: { display: false },
					tooltip: {
						callbacks: {
							label: (item) => measurementLabel(
								sizeMeasurements[item.dataIndex].gpu.name,
								sizeMeasurements[item.dataIndex].measurement,
							),
						},
					},
				},
				onResize(chart, size) {	applyFontAtWidth(chart, size.width); }
			},
		});

		sizeCanvas.addEventListener("pointerdown", (event) => {
			if (event.button !== 0) { return; }
			const gpu = gpuAtPointer(event);
			if (!gpu) {	return;	}
			dragPointerId = event.pointerId;
			dragSelection = !selectedGPUs.has(gpu.name);
			visitedGPUs = new Set();
			selectGPU(gpu);
			sizeCanvas.setPointerCapture(event.pointerId);
			event.preventDefault();
		});
		sizeCanvas.addEventListener("pointermove", (event) => {
			if (event.pointerId !== dragPointerId) { return; }
			const gpu = gpuAtPointer(event);
			if (gpu) { selectGPU(gpu); }
		});
		const endDrag = (event) => {
			if (event.pointerId !== dragPointerId) { return; }
			dragPointerId = null;
			visitedGPUs.clear();
		};
		sizeCanvas.addEventListener("pointerup", endDrag);
		sizeCanvas.addEventListener("pointercancel", endDrag);
		sizeCanvas.addEventListener("lostpointercapture", endDrag);

		sizeSlider.addEventListener("input", updateCharts);
		compareButton.addEventListener("click", () => {
			comparing = !comparing;
			sizeView.hidden = comparing;
			comparisonView.hidden = !comparing;
			compareButton.textContent = comparing ? "Show all GPUs" : "Compare selected";
			sizeSliderWhole.style.visibility = comparing ? "hidden" : "visible";
			updateCharts();
			if (comparing) { lineChart.resize(); } else { sizeChart.resize(); }
		});
		updateCharts();

		function updateCharts() {
			const size = sizes[Number(sizeSlider.value)];
			const selected = gpus.filter((gpu) => selectedGPUs.has(gpu.name));
			const sliderPosition = sizes.length === 1 ? 50 : Number(sizeSlider.value) / (sizes.length - 1) * 100;
			sizeLabel.value = `${gridSizeLabel(size)}\n(${compactCellCount(size)} cells)`;
			sizeLabel.title = `${numberFormat.format(size)} cells`;
			sizeLabel.style.left = `${sliderPosition}%`;
			sizeLabel.style.transform = sliderPosition === 0
				? "translateX(0)"
				: sliderPosition === 100 ? "translateX(-100%)" : "translateX(-50%)";

			const bandDatasets = [];
			const meanDatasets = selected.map((gpu) => {
				const color = colorFor(selectedColors.get(gpu.name));
				const measurements = sizes.map((cells) => benchmarkAt(gpu, cells));
				const meanData = measurements.map((measurement) =>
					measurement ? measurement.throughput / 1e6 : null);
				if (measurements.some((measurement) => measurement && measurement.samples > 1)) {
					const bandColor = `hsla(${selectedColors.get(gpu.name)}, 72%, 38%, 0.18)`;
					bandDatasets.push(
						{
							label: gpu.name,
							data: measurements.map((measurement) =>
								measurement ? Math.max(0, measurement.throughput - measurement.stdDev) / 1e6 : null),
							borderColor: "transparent",
							backgroundColor: bandColor,
							pointRadius: 0,
							fill: false,
							spanGaps: false,
							hideLegend: true,
						},
						{
							label: gpu.name,
							data: measurements.map((measurement) =>
								measurement ? (measurement.throughput + measurement.stdDev) / 1e6 : null),
							borderColor: "transparent",
							backgroundColor: bandColor,
							pointRadius: 0,
							fill: "-1",
							spanGaps: false,
							hideLegend: true,
						},
					);
				}
				return {
					label: gpu.name,
					data: meanData,
					borderColor: color,
					backgroundColor: color,
					pointRadius: gpu.benchmarks.length === 1 ? 4 : 0,
					pointHoverRadius: 4,
					pointHitRadius: 20,
					spanGaps: false,
					tension: 0,
				};
			});
			lineChart.data.datasets = [...bandDatasets, ...meanDatasets];
			lineChart.update();

			sizeMeasurements = gpus
				.map((gpu) => ({ gpu, measurement: benchmarkAt(gpu, size) }))
				.filter((item) => item.measurement)
				.sort((a, b) =>
					a.measurement.throughput - b.measurement.throughput ||
					a.gpu.name.localeCompare(b.gpu.name));
			sizeChart.data.labels = sizeMeasurements.map((item) => item.gpu.name);
			sizeChart.options.scales.y.suggestedMax = Math.max(
				0,
				...sizeMeasurements.map((item) =>
					(item.measurement.throughput + item.measurement.stdDev) / 1e6),
			);
			sizeChart.data.datasets = [{
				data: sizeMeasurements.map((item) => item.measurement.throughput / 1e6),
				errorBars: sizeMeasurements.map((item) => item.measurement.stdDev / 1e6),
				backgroundColor: sizeMeasurements.map((item) =>
					selectedGPUs.has(item.gpu.name)
						? colorFor(selectedColors.get(item.gpu.name))
						: (selected.length > 0 ? "#bbb" : "#90c")),
			}];
			sizeChart.update();
			applyFontAtWidth(sizeChart);

			compareButton.disabled = selectedGPUs.size === 0 && !comparing;
			status.textContent = "";
		}

		function gpuAtPointer(event) {
			const [element] = sizeChart.getElementsAtEventForMode(
				event,
				"nearest",
				{ intersect: true },
				true,
			);
			return element && sizeMeasurements[element.index] && sizeMeasurements[element.index].gpu;
		}

		function selectGPU(gpu) {
			if (visitedGPUs.has(gpu.name)) { return; }
			visitedGPUs.add(gpu.name);
			if (dragSelection) {
				if (!selectedGPUs.has(gpu.name)) {
					selectedGPUs.add(gpu.name);
					selectedColors.set(gpu.name, nextSelectionHue());
				}
			} else {
				selectedGPUs.delete(gpu.name);
				selectedColors.delete(gpu.name);
			}
			updateCharts();
		}

		function applyFontAtWidth(chart, width = chart.width) {
			const gpuCount = chart.data.labels.length;
			if (gpuCount === 0) { return; }
			const graphWidth = Math.max(0, width - 75); // Approx. width of actual graph without labels
			const nextSize = Math.max(6, Math.min(12, graphWidth / gpuCount));
			if (chart.options.scales.x.ticks.font.size !== nextSize) {
				chart.options.scales.x.ticks.font.size = nextSize;
				chart.update();
			}
		}

		function nextSelectionHue() {
			const usedHues = [...selectedColors.values()];
			if (usedHues.length === 0) { return 210; }
			usedHues.push(285);

			let bestHue = 0;
			let greatestDistance = -1;
			for (let hue = 0; hue < 360; hue++) {
				const distance = Math.min(...usedHues.map((usedHue) => {
					const difference = Math.abs(hue - usedHue);
					return Math.min(difference, 360 - difference);
				}));
				if (distance > greatestDistance) {
					bestHue = hue;
					greatestDistance = distance;
				}
			}
			return bestHue;
		}
	}

	function benchmarkAt(gpu, size) {
		return gpu.benchmarks.find((point) => point.cells === size);
	}

	function measurementLabel(gpuName, measurement) {
		if (!measurement) {	return gpuName;	}
		const average = numberFormat.format(measurement.throughput / 1e6);
		if (measurement.samples < 2) { return `${gpuName}: ${average} million cells/s`;	}
		const deviation = numberFormat.format(measurement.stdDev / 1e6);
		return `${gpuName}: ${average} ± ${deviation} million cells/s (n=${measurement.samples})`;
	}

	function gridSizeLabel(cells) {
		const side = Math.round(Math.sqrt(cells));
		return side * side === cells
			? `${numberFormat.format(side)}×${numberFormat.format(side)}`
			: numberFormat.format(cells);
	}

	function compactCellCount(cells) {
		if (cells >= 1e6) {
			return `${Number((cells / 1e6).toFixed(1))}M`;
		}
		if (cells >= 1e3) {
			return `${Number((cells / 1e3).toFixed(1))}K`;
		}
		return numberFormat.format(cells);
	}

	function colorFor(hue) {
		return `hsl(${hue}, 72%, 38%)`;
	}
})();
