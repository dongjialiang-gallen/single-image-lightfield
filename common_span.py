"""Run a shared-span comparison on the same six controlled scenes."""
import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from synthesize import CAP, GAINS, PROBES, Renderer, normalize, risk, scene


def main():
    parser = ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    depths = [normalize(scene(i)[1]) for i in range(6)]
    renderers = [Renderer(depth) for depth in depths]
    feasible = [
        float(gain)
        for gain in GAINS
        if all(risk(renderer, gain, PROBES)[0] <= CAP for renderer in renderers)
    ]
    shared = max(feasible)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["scene", "gain", "sweep_disparity_per_width",
                         "worst_interior_holes", "worst_border_holes"])
        positions = np.linspace(-1, 1, 66)
        for i, (depth, renderer) in enumerate(zip(depths, renderers)):
            interior, border = risk(renderer, shared, positions)
            spread = np.quantile(depth, .95) - np.quantile(depth, .05)
            writer.writerow([f"geometry_{i}", shared, 2 * shared * spread, interior, border])


if __name__ == "__main__":
    main()
