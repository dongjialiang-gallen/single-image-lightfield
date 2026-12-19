"""Horizontal forward rendering and view-span selection."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

CAP = .016
GAINS = np.arange(0., 0.081, .01)
PROBES = [-1., -.5, .5, 1.]
BASELINE_GAIN = .04


def resize(array, size):
    return np.asarray(Image.fromarray(array).resize(size, Image.Resampling.BILINEAR))


class Renderer:
    def __init__(self, depth, rgb=None):
        self.depth = depth
        self.rgb = rgb
        self.height, self.width = depth.shape
        self.rows = np.arange(self.height)[:, None] * self.width
        self.columns = np.arange(self.width)
        self.indices = np.arange(depth.size).reshape(depth.shape)
        # Nearer samples win collisions. Lower fractional offset breaks depth ties.
        self.depth_codes = np.round((depth + 2) * 500).astype(np.int64)

    def render(self, offset, color=False):
        target = self.columns + offset * self.width * self.depth
        winner = np.full(self.depth.size, -1, dtype=np.int64)
        coord = np.floor(target).astype(np.int64)
        for step in (0, 1):
            column = coord + step
            distance = abs(column - target)
            valid = (column >= 0) & (column < self.width) & (distance < .99999)
            priority = self.depth_codes * 32 + np.round((1 - distance) * 30).astype(np.int64)
            code = priority * self.depth.size + self.indices
            np.maximum.at(winner, (self.rows + column)[valid], code[valid])
        winner = winner.reshape(self.depth.shape)
        missing = winner < 0
        if not color:
            return missing
        source = np.maximum(winner, 0) % self.depth.size
        # Use the farther visible neighbor when a gap lies between two surfaces.
        left = np.maximum.accumulate(np.where(missing, -1, self.columns), axis=1)
        right = np.minimum.accumulate(np.where(missing, self.width, self.columns)[:, ::-1], axis=1)[:, ::-1]
        left_source = np.take_along_axis(source, np.maximum(left, 0), axis=1)
        right_source = np.take_along_axis(source, np.minimum(right, self.width-1), axis=1)
        use_left = (right == self.width) | ((left >= 0) &
                   (self.depth.flat[left_source] <= self.depth.flat[right_source]))
        source = np.where(missing, np.where(use_left, left_source, right_source), source)
        return self.rgb.reshape(-1, 3)[source], missing


def risk(renderer, gain, positions):
    crop = int(np.ceil(GAINS[-1] * renderer.width)) + 1
    peak, border_peak = 0., 0.
    for position in positions:
        missing = renderer.render(gain * position)
        peak = max(peak, missing[:, crop:-crop].mean())
        border_peak = max(border_peak, np.concatenate((missing[:, :crop], missing[:, -crop:]), axis=1).mean())
    return peak, border_peak


def normalize(raw):
    lo, focus, hi = np.quantile(raw, [.01, .5, .99])
    if hi-lo < 1e-7:
        return np.zeros_like(raw)
    return np.clip((raw-focus)/(hi-lo), -1, 1).astype(np.float32)


def choose(depth, probe_width):
    spread = np.quantile(depth, .9) - np.quantile(depth, .1)
    probe_height = round(depth.shape[0] * probe_width / depth.shape[1])
    probe = Renderer(resize(depth, (probe_width, probe_height)))
    sweep = [(float(g), *risk(probe, g, PROBES)) for g in GAINS]
    best = max(g for g, interior, _ in sweep if interior <= CAP)
    return {'fixed': BASELINE_GAIN, 'percentile': min(float(GAINS[-1]), BASELINE_GAIN*.65/max(.1, spread)),
            'risk': best}, sweep


def scene(index, width=372, height=682):
    y, x = np.mgrid[:height, :width].astype(np.float32)
    x /= width
    y /= height
    rgb = np.stack((40 + 24*np.sin(y*65)*np.cos(x*43),
                    60 + 32*np.sin(y*61)*np.cos(x*53),
                    82 + 25*np.sin(y*72)*np.cos(x*38)), axis=2)
    depth = .12 + x*.11 + y*.025
    for k in range(index+2):
        center = .20 + .6*(k+.5)/(index+2)
        u = (x-center)/( .23 if index == 0 else .14/(1+.36*index))
        v = (y-(.38 + .10*np.sin(k*2.1+index)))/(.20+.045*np.cos(k))
        mask = (u*u+v*v < 1) & (y < .72)
        z = .40 + .06*k + .08*np.sqrt(np.maximum(1-u*u-v*v, 0))
        visible = mask & (z > depth)
        shade = np.clip(.85-u*.24-v*.18, .4, 1.2)
        palette = np.array([164+12*(k%3), 115+22*(k%4), 69+30*(k%5)])
        rgb[visible] = shade[visible,None]*palette
        depth[visible] = z[visible]
    return np.clip(rgb, 0, 255).astype(np.uint8), depth.astype(np.float32)


def quilt(path, renderer, gain):
    result = Image.new('RGB', (4092, 4092))
    for index, position in enumerate(np.linspace(-1, 1, 66)):
        rgb, _ = renderer.render(gain*position, color=True)
        result.paste(Image.fromarray(rgb), (372*(index%11), 682*(5-index//11)))
    result.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--depth', type=Path, help='Swift .bin or NumPy .npy depth, larger values nearer')
    parser.add_argument('--probe-width', type=int, default=124, choices=[124, 248, 372])
    args = parser.parse_args()
    if bool(args.input) != bool(args.depth):
        parser.error('--input and --depth must be used together')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.input:
        rgb = np.asarray(ImageOps.fit(Image.open(args.input).convert('RGB'), (372, 682)))
        if args.depth.suffix == '.bin':
            with args.depth.open('rb') as file:
                width, height = np.fromfile(file, '<u4', count=2)
                raw = np.fromfile(file, '<f4').reshape(int(height), int(width))
        else:
            raw = np.load(args.depth).astype(np.float32)
        if raw.ndim != 2 or not np.isfinite(raw).all():
            parser.error('depth must be a finite 2D array')
        scenes = [('single_image', rgb, resize(raw, (372, 682)))]
    else:
        scenes = [(f'geometry_{i}', *scene(i)) for i in range(6)]
    flat = Renderer(np.full((32, 124), .3, dtype=np.float32))
    assert risk(flat, .08, PROBES)[0] == 0.
    rows, sweeps = [], []
    for name, rgb, raw in scenes:
        depth = normalize(raw)
        start = perf_counter()
        choices, sweep = choose(depth, args.probe_width)
        elapsed = perf_counter()-start
        renderer = Renderer(depth, rgb)
        assert not renderer.render(0).any()
        disparity_range = np.quantile(depth, .95) - np.quantile(depth, .05)
        for gain, interior, border in sweep:
            sweeps.append([name, gain, interior, border])
        for method, gain in choices.items():
            peak, border = risk(renderer, gain, np.linspace(-1, 1, 66))
            rows.append([name, method, gain, 2 * gain * disparity_range, peak, border,
                         elapsed if method == 'risk' else ''])
            if args.probe_width == 124 and name in ('geometry_2', 'single_image'):
                quilt(args.output / f'{name}_{method}_qs11x6a0.5625.png', renderer, gain)
        if args.probe_width == 124 and name in ('geometry_2', 'single_image'):
            Image.fromarray(rgb).save(args.output / f'{name}_input.png')
    with (args.output/'metrics.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['scene','method','gain','sweep_disparity_per_width','worst_interior_holes',
                         'worst_border_holes','selection_seconds'])
        writer.writerows(rows)
    with (args.output/'probe_sweep.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['scene','gain','worst_interior_holes','worst_border_holes'])
        writer.writerows(sweeps)


if __name__ == '__main__':
    main()
