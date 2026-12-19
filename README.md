# Single-Image Multi-View Synthesis for Glasses-Free 3D Displays

This repository contains the span-selection experiments for the paper, plus code to estimate depth from one photograph and export a 66-view Looking Glass Go quilt. The quilt format was checked in software. Physical playback was outside the reported experiments.

## Paper tables and archived results

| Paper table | CSV files |
|---|---|
| Table 1 · Six procedural scenes | [124 px metrics and baselines](results/synthetic/metrics.csv), [372 px metrics](results/native_probe/metrics.csv), [shared-span control](results/native_probe/common_span.csv) |
| Table 2 · Astronaut example | [Single-image metrics](results/photo/metrics.csv) |
| Table 3 · Extended evaluation | [Extended metrics](results/extended/extended_metrics.csv), grouped by cohort and method |
| Table 4 · Photo-wise results | [Extended metrics](results/extended/extended_metrics.csv), filter `cohort=Photographs` and `method=Risk 372` |

CSV fractions are multiplied by 100 to obtain the percentages in the tables. Group results average the worst-view rate across scenes. Use the saved CSVs for the reported timings. A new run measures the local machine.

## Reproduce the procedural experiments

Install Python 3, NumPy and Pillow. Run these commands from the repository root. The `reproduced/` directory mirrors the archived `results/` layout so the published CSVs stay intact.

```sh
python3 -m pip install -r requirements.txt
python3 synthesize.py reproduced/synthetic
python3 synthesize.py reproduced/native_probe --probe-width 372
python3 common_span.py reproduced/native_probe/common_span.csv
mkdir -p reproduced/extended
python3 extended_experiments.py reproduced/extended/extended_metrics.csv
```

## Reproduce the photograph experiments and export a quilt

On macOS, install Apple's command line developer tools and download `DepthAnythingV2SmallF16P6.mlpackage` from the [Apple Core ML model gallery](https://developer.apple.com/machine-learning/models/). Prepare a portrait RGB PNG at 372 × 682. Use that same portrait in both steps.

```sh
swift infer_depth.swift DepthAnythingV2SmallF16P6.mlpackage portrait.png depth.bin
python3 synthesize.py reproduced/photo --input portrait.png --depth depth.bin
```

For Table 2 use `astronaut.png`. For all five Table 3 and 4 photographs, fetch `astronaut.png`, `camera.png`, `chelsea.png`, `coffee.png`, and `rocket.jpg` from [scikit-image v0.22.0](https://github.com/scikit-image/scikit-image/tree/v0.22.0/skimage/data). Convert each to RGB, crop with Pillow `ImageOps.fit(rgb, (372, 682))`, and run the Swift command once per portrait. Store the resulting `.bin` files by original stem under `depth_outputs/`, then run:

```sh
mkdir -p reproduced/extended
python3 extended_experiments.py reproduced/extended/extended_metrics.csv --depth-dir depth_outputs
```

The renderer uses horizontal splatting with depth ordering and fills unsupported pixels from neighboring samples. Measurements report support before filling, with the inner image and border bands measured separately. Quilt PNGs use the [official Looking Glass layout](https://lfdocs.lookingglassfactory.com/keyconcepts/quilts).

## Dense reference and probe-count ablation

Table 5 uses [probe_ablation.csv](results/probe_ablation/probe_ablation.csv). The reference scans all 66 output positions for every candidate gain at 372 px. Nested 2, 4 and 8-view probes are evaluated at 124, 248 and 372 px on the same 17 cases. `oracle_gain` is the dense reference gain, `violates_cap` is measured on the dense grid, and `selection_seconds` covers the gain search alone. Use the median of the 17 times per configuration.

```sh
mkdir -p reproduced/probe_ablation
python3 probe_ablation.py reproduced/probe_ablation/probe_ablation.csv --depth-dir depth_outputs
```

Omit `--depth-dir` to repeat just the twelve synthetic cases.
