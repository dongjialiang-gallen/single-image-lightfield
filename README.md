# Single-Image Multi-View Synthesis for Glasses-Free 3D Displays

Python 3 with NumPy and Pillow reproduces the synthetic pilot. For image inference on macOS, install Apple's command line developer tools and download the official Depth Anything V2 Small F16 P6 Core ML package from https://developer.apple.com/machine-learning/models/.

```sh
python3 -m pip install -r requirements.txt
python3 synthesize.py results/geometry
python3 synthesize.py results/full_resolution_probe --probe-width 372
```

For a photograph, prepare a portrait PNG at 372 × 682 with the subject framed before inference. The same pixels must be used in both commands. The external model package is not bundled.

```sh
swift infer_depth.swift DepthAnythingV2SmallF16P6.mlpackage portrait.png depth.bin
python3 synthesize.py results/photo --input portrait.png --depth depth.bin
```

The geometry pilot uses analytic relative inverse depths. The photo path uses model predictions with larger values nearer. The tests compare peak pre-fill interior holes and effective horizontal disparity. Boundary holes are measured separately. Timing in metrics.csv covers the low-resolution sweep only. A zero-span candidate handles images with no nonzero feasible span. The renderer uses approximate horizontal two-pixel splats and farther-neighbor filling.

The generated PNGs use 66 tiles in the official Go layout. Their physical display has to be confirmed separately. See https://lfdocs.lookingglassfactory.com/keyconcepts/quilts and https://lfdocs.lookingglassfactory.com/getting-started/looking-glass-go/advanced-playlist-creation.

The shared-span control uses the same native-width probes and chooses one common value across the six procedural scenes.

```sh
python3 common_span.py results/full_resolution_probe/common_span.csv
```

## Extended evaluation

The paper adds six analytic stress cases and five photographs. Running the command below without `--depth-dir` reproduces the stress cohort. For the photo cohort, download the five named files from the scikit-image v0.22.0 source directory `skimage/data` (astronaut.png, camera.png, chelsea.png, coffee.png, rocket.jpg). Convert them to RGB and use Pillow `ImageOps.fit(rgb, (372, 682))` with default positioning. Run the Swift depth command on each portrait. Pass the folder of the resulting five identically named `.bin` maps to the evaluator.

```sh
python3 extended_experiments.py results/extended.csv --depth-dir depth_outputs
```

The CSV records the selected gain, disparity, worst pre-fill interior and border losses, selection time and the output violation flag. Models and original photos are fetched from their official sources.
