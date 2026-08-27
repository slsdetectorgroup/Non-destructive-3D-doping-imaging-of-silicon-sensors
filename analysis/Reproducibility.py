#!/usr/bin/env python3
"""
Reproducibility.py -- voxel-wise reproducibility of the extracted doping maps.

Compares two independent measurements of the same sensor, processed with an
identical analysis chain, over the voxels where both maps fall inside the
physical doping window.  For every voxel

    r = (n_1 - n_2) / ((n_1 + n_2) / 2)

and the distribution of r is characterised by its mean and standard deviation.
The mean is the common-mode offset between the two sessions; the width divided
by sqrt(2) is the per-voxel reproducibility of a single map.

    python Reproducibility.py sensor5_doping_run1.npy sensor5_doping_run2.npy

Requires numpy.
"""

import argparse

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npyfiles", nargs=2, metavar="NPY",
                   help="the two doping maps to compare, shape (NY, NX, n_depth)")
    p.add_argument("--depth", type=float, nargs=2, default=(90., 280.),
                   metavar=("Z_MIN", "Z_MAX"), help="depth range [um]")
    p.add_argument("--step", type=float, default=10., help="depth step [um]")
    p.add_argument("--doping", type=float, nargs=2, default=(1e11, 5e11),
                   metavar=("N_MIN", "N_MAX"),
                   help="doping window both maps must lie in [cm^-3]")
    p.add_argument("--max-rel", type=float, default=0.1,
                   help="half-width of the fitted range of r")
    args = p.parse_args()

    n1, n2 = (np.load(f) for f in args.npyfiles)
    if n1.shape != n2.shape:
        raise SystemExit(f"shape mismatch: {n1.shape} vs {n2.shape}")

    k = slice(int(round(args.depth[0] / args.step)),
              int(round(args.depth[1] / args.step)) + 1)
    n1, n2 = n1[:, :, k].astype(np.float64), n2[:, :, k].astype(np.float64)

    lo, hi = args.doping
    valid = (n1 > lo) & (n1 < hi) & (n2 > lo) & (n2 < hi)
    r = 2. * (n1[valid] - n2[valid]) / (n1[valid] + n2[valid])
    if not r.size:
        raise SystemExit("no voxel passes the doping window")

    core = np.abs(r) < args.max_rel
    mean, std = r[core].mean(), r[core].std()

    print(f"{n1.shape[0]}x{n1.shape[1]} pixels, {n1.shape[2]} depths "
          f"({args.depth[0]:g}-{args.depth[1]:g} um in {args.step:g} um steps)")
    print(f"  {valid.sum()} voxels in {lo:.1e}-{hi:.1e} cm^-3 "
          f"({valid.mean():.2%} of the stack)")
    print(f"  {core.mean():.2%} of them within +-{100 * args.max_rel:g}%")
    print(f"  mean {100 * mean:+.2f}%  (common-mode session offset)")
    print(f"  sigma {100 * std:.2f}%  ->  reproducibility {100 * std / np.sqrt(2):.2f}% "
          f"per voxel and map")


if __name__ == "__main__":
    main()