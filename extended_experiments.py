"""Extended geometric and photographic span-selection tests."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from synthesize import CAP, GAINS, Renderer, choose, normalize, resize, risk


def geometric_cases():
    y, x = np.mgrid[:682, :372].astype(np.float32)
    x /= 372
    y /= 682
    background = np.broadcast_to(.15 + .12 * y, x.shape)
    return {
        'frontoparallel': np.full_like(x, .3),
        'slanted': .1 + .6 * x + .2 * y,
        'pickets': np.where((x > .20) & (x < .80) & (y > .15) & (y < .84)
                            & (np.mod(x*14, 1) < .25), .8, background),
        'window_grid': np.where((x > .17) & (x < .83) & (y > .12) & (y < .87)
                                & ((np.mod(x*8, 1) < .13) | (np.mod(y*6, 1) < .12)), .82, background),
        'steps': np.where((x > .17) & (x < .83) & (y > .15) & (y < .88),
                          .29 + .08*np.floor(x*7), background),
        'crossing_bars': np.where(abs(x+.5*y-.74) < .035, .94,
                                  np.where(abs(x-.52*y-.26)<.05, .65, background)),
    }


def read_depth(path):
    with path.open('rb') as f:
        width, height = np.fromfile(f, '<u4', count=2)
        data = np.fromfile(f, '<f4').reshape(int(height), int(width))
    if not np.isfinite(data).all():
        raise ValueError(f'Non-finite values in {path}')
    return resize(data, (372, 682))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--depth-dir', type=Path)
    args = parser.parse_args()
    groups = {'Stress geometry': geometric_cases()}
    if args.depth_dir:
        groups['Photographs'] = {p.stem: read_depth(p) for p in sorted(args.depth_dir.glob('*.bin'))}
    positions = np.linspace(-1, 1, 66)
    with args.output.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['cohort','scene','method','gain','disparity','interior','border',
                         'selection_seconds','violates_cap'])
        for cohort, cases in groups.items():
            for name, depth in cases.items():
                depth = normalize(depth)
                renderer = Renderer(depth)
                disparity = np.quantile(depth,.95) - np.quantile(depth,.05)
                results = {}
                for width in (124, 248, 372):
                    start = perf_counter()
                    choices, _ = choose(depth, width)
                    elapsed = perf_counter() - start
                    results[f'Risk {width}'] = (choices['risk'], elapsed)
                    if width == 124:
                        results['Fixed'] = (choices['fixed'], '')
                        results['Percentiles'] = (choices['percentile'], '')
                measured = {}
                for method, (gain, elapsed) in results.items():
                    if gain not in measured:
                        measured[gain] = risk(renderer, gain, positions)
                    interior, border = measured[gain]
                    writer.writerow([cohort, name, method, gain, 2*gain*disparity, interior,
                                     border, elapsed, int(interior>CAP)])


if __name__ == '__main__':
    main()
