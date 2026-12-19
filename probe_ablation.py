"""Compare nested probe sets against dense search over the same span grid."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from extended_experiments import geometric_cases, read_depth
from synthesize import CAP, GAINS, Renderer, normalize, resize, risk, scene

WIDTHS = (124, 248, 372)
PROBES = {2: [0, 65], 4: [0, 16, 49, 65],
          8: [0, 9, 16, 27, 38, 49, 56, 65]}
VIEWS = np.linspace(-1., 1., 66)


def search(depth, width, indices):
    start = perf_counter()
    height = round(depth.shape[0] * width / depth.shape[1])
    probe = Renderer(resize(depth, (width, height)))
    curve = [risk(probe, gain, VIEWS[indices]) for gain in GAINS]
    chosen = max(i for i, (interior, _) in enumerate(curve) if interior <= CAP)
    return chosen, curve, perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--depth-dir', type=Path)
    args = parser.parse_args()
    groups = {'original': {f'ellipses_{i}': scene(i)[1] for i in range(6)},
              'stress': geometric_cases()}
    if args.depth_dir:
        groups['photographs'] = {p.stem: read_depth(p) for p in sorted(args.depth_dir.glob('*.bin'))}
    with args.output.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['cohort','scene','width','probe_count','gain','oracle_gain','disparity',
                         'full_interior','full_border','violates_cap','selection_seconds'])
        for group, scenes in groups.items():
            for name, raw in scenes.items():
                depth = normalize(raw)
                spread = np.quantile(depth, .95) - np.quantile(depth, .05)
                oracle, dense_curve, dense_time = search(depth, depth.shape[1], np.arange(66))
                configs = [(depth.shape[1], 66, oracle, dense_time)]
                for width in WIDTHS:
                    for count, indices in PROBES.items():
                        selected, _, elapsed = search(depth, width, indices)
                        configs.append((width, count, selected, elapsed))
                for width, count, choice, elapsed in configs:
                    interior, border = dense_curve[choice]
                    gain = GAINS[choice]
                    writer.writerow([group, name, width, count, gain, GAINS[oracle], 2*gain*spread,
                                     interior, border, int(interior>CAP), elapsed])
                f.flush()


if __name__ == '__main__':
    main()
