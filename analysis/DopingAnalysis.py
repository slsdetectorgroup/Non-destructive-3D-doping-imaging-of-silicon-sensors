#!/usr/bin/env python3
"""
DopingAnalysis.py -- regenerate the 3D doping map from the archived data.

    z_dep  ->  1/C^2  ->  piecewise linear fit of V_bias against 1/C^2  ->  n(x, y, z)

Reads ``bias_voltage`` and ``depletion_depth`` from the HDF5 archive and writes
n(x, y, z) as a .npy array of shape (NY, NX, thickness/step + 1) in cm^-3,
indexed along the last axis by depth/step.

Within each depth window the slope dV/d(1/C^2) is obtained by unweighted
ordinary least squares, and

    n = 2 / (q0 * eps_Si * A_pixel^2) * dV/d(1/C^2)

    python DopingAnalysis.py input.h5 output.npy

Requires numpy and h5py.
"""

import argparse

import h5py
import numpy as np

EPS0 = 8.854187e-12       # F/m
Q0 = 1.60217663e-19       # C


def inv_c2(z_um, eps_a):
    """1/C^2 in fF^-2 from the depletion depth, planar-capacitance model C = eps*A/z."""
    return (z_um * 1e-6) ** 2 / eps_a ** 2 * 1e-30


def main():
    p = argparse.ArgumentParser()
    p.add_argument("h5file")
    p.add_argument("outfile")
    p.add_argument("--step", type=int, default=10, help="depth window width [um]")
    p.add_argument("--z-min", type=int, default=80, help="first fitted depth [um]")
    p.add_argument("--z-max", type=int, default=None,
                   help="last fitted depth [um] (default: sensor thickness)")
    p.add_argument("--rows", type=int, default=25, help="rows read per block")
    args = p.parse_args()

    with h5py.File(args.h5file, "r") as f:
        volts = f["bias_voltage"][:].astype(np.float64)[:, None, None]
        n_bias, ny, nx = f["depletion_depth"].shape
        eps = float(f.attrs["epsilon_r_silicon"]) * EPS0
        area = (float(f.attrs["pixel_pitch_um"]) * 1e-6) ** 2
        eps_a = eps * area

        z_max = args.z_max or int(f.attrs["nominal_thickness_um"])
        depths = range(args.z_min, z_max + 1, args.step)
        n_depth = z_max // args.step + 1
        # slope dV/d(1/C^2) [V fF^2]  ->  n [cm^-3];  the pixel area cancels out
        coef = 2.0 / (Q0 * eps * area ** 2) * 1e-30 * 1e-6
        windows = {z: (inv_c2(z - args.step // 2, eps_a),
                       inv_c2(z + args.step // 2, eps_a)) for z in depths}

        print(f"{n_bias} bias steps, {nx}x{ny} pixels, "
              f"depths {args.z_min}-{z_max} um in {args.step} um steps")

        doping = np.zeros((ny, nx, n_depth), dtype=np.float32)
        for y0 in range(0, ny, args.rows):
            block = f["depletion_depth"][:, y0:y0 + args.rows, :].astype(np.float64)
            xs = inv_c2(block, eps_a)
            del block
            for z in depths:
                lo, hi = windows[z]
                m = (xs >= lo) & (xs <= hi)
                xc = np.where(m, xs - 0.5 * (lo + hi), 0.0)   # centred for conditioning
                n = m.sum(0)
                sx, sy = xc.sum(0), (m * volts).sum(0)
                sxx, sxy = (xc * xc).sum(0), (xc * volts).sum(0)
                det = n * sxx - sx * sx
                ok = (n >= 2) & (det > 0)
                slope = np.divide(n * sxy - sx * sy, det,
                                  out=np.zeros_like(det), where=ok)
                doping[y0:y0 + args.rows, :, z // args.step] = coef * slope
            print(f"  rows {y0}-{min(y0 + args.rows, ny)}/{ny}", end="\r")
    np.save(args.outfile, doping)
    print(f"\nwrote {args.outfile}  {doping.shape}")

if __name__ == "__main__":
    main()