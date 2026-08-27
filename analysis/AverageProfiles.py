#!/usr/bin/env python3
"""
AverageProfiles.py -- Extended Data figure: statistical validation of the extraction.

    a  pixel-wise 1/C^2 against bias voltage
    b  pixel-wise doping concentration against depth

Both panels show the median curves; only unfitted pixels (zero) and a margin of 
MARGIN pixels around the sensor edge are removed.

Panel a is evaluated at the JUNGFRAU pixel area for all sensors, so the
JUNGFRAU-based sensor is shown as measured and the MOENCH-based ones are scaled
by (A_MOENCH / A_JUNGFRAU)^2.

Reads cv/<sensor>.h5 (bias_voltage, depletion_depth) and derived/<sensor>.npy,
and writes Methods_CV_Doping.pdf and .jpg.

    python AverageProfiles.py /path/to/DataRepo/cv /path/to/DataRepo/derived

Requires numpy, h5py and matplotlib.
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

EPS0 = 8.854187e-12       # F/m
REF_PITCH_UM = 75.0       # JUNGFRAU pixel pitch, the common area of panel a
DEPTH_STEP_UM = 10.0      # depth step of the doping maps
MARGIN = 15               # edge pixels excluded, as in the depletion-voltage maps
ROWS = 32                 # rows read per block
N_BINS = 20000            # bins of the streamed 1/C^2 distribution
QUANTILES = (0.15865, 0.5, 0.84135)      # -1 sigma, median, +1 sigma of a Gaussian

# --- what is shown ---------------------------------------------------------
SENSORS = [
    dict(label="Sensor 3 (Foundry A)", color="#3D7A99",
         cv="sensor3_cv.h5", doping="sensor3_doping.npy"),
    dict(label="Sensor 4 (Foundry A)", color="#D19E52",
         cv="sensor4_cv.h5", doping="sensor4_doping.npy"),
    dict(label="Sensor 5 (Foundry B)", color="#C45B4D",
         cv="sensor5_cv_run1.h5", doping="sensor5_doping_run1.npy"),
]

# --- style -----------------------------------------------------------------
WIDTH_MM, ASPECT = 135.0, 1 / 2.2
FONT_COLOR = "#333333"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "font.size": 7,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.5,
    "text.color": FONT_COLOR,
    "axes.labelcolor": FONT_COLOR,
    "xtick.color": FONT_COLOR,
    "ytick.color": FONT_COLOR,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "legend.frameon": False,
})


def hist_quantiles(counts, edges):
    """Quantiles of each row of a histogram, by interpolating its CDF."""
    out = np.full((len(counts), len(QUANTILES)), np.nan)
    for i, row in enumerate(counts):
        cdf = np.cumsum(row)
        if cdf[-1] > 0:
            out[i] = np.interp([q * cdf[-1] for q in QUANTILES], cdf, edges[1:])
    return out.T


def inv_c2_profile(path):
    """Median and sigma_68 of 1/C^2 [fF^-2] per bias step, at the reference area.

    The bias stack does not fit in memory, so the distribution of each bias step
    is accumulated as a histogram and the quantiles are read off its CDF.  The
    range is fixed by the sensor thickness and the bin width stays below 1e-4 of
    the plateau, far finer than the width of the distribution itself.
    """
    with h5py.File(path, "r") as f:
        bias = f["bias_voltage"][:].astype(np.float64)
        n_bias, ny, nx = f["depletion_depth"].shape
        eps_a = float(f.attrs["epsilon_r_silicon"]) * EPS0 \
            * (REF_PITCH_UM * 1e-6) ** 2
        scale = 1e-42 / eps_a ** 2         # (z [um] * 1e-6)^2 / eps_a^2 * 1e-30

        z_max = 1.2 * float(f.attrs["nominal_thickness_um"])
        edges = np.linspace(0., z_max ** 2 * scale, N_BINS + 1)
        to_bin = N_BINS / edges[-1]
        offset = (np.arange(n_bias) * N_BINS)[:, None, None]

        counts = np.zeros(n_bias * N_BINS, np.int64)
        for y0 in range(MARGIN, ny - MARGIN, ROWS):
            sl = slice(y0, min(y0 + ROWS, ny - MARGIN))
            z = f["depletion_depth"][:, sl, MARGIN:nx - MARGIN].astype(np.float64)
            good = np.isfinite(z) & (z > 0)     # 0 marks masked/dead pixels
            inv = np.square(z, out=z)
            inv *= scale
            idx = np.clip(inv * to_bin, 0, N_BINS - 1).astype(np.int32)
            idx += offset
            counts += np.bincount(idx[good], minlength=counts.size)
            del z, good, inv, idx

    lo, med, hi = hist_quantiles(counts.reshape(n_bias, N_BINS), edges)
    ok = np.isfinite(med)
    return bias[ok], med[ok], 0.5 * (hi - lo)[ok]


def doping_profile(path):
    """Median and sigma_68 of the doping [1e11 cm^-3] per depth."""
    a = np.load(path)[MARGIN:-MARGIN, MARGIN:-MARGIN]
    a = np.asarray(a, np.float32) * np.float32(1e-11)
    a[~(a > 0)] = np.nan                   # unfitted and unphysical voxels
    ok = np.isfinite(a).any((0, 1))
    lo, med, hi = np.nanpercentile(a[:, :, ok], [100 * q for q in QUANTILES],
                                   axis=(0, 1))
    return np.flatnonzero(ok) * DEPTH_STEP_UM, med, 0.5 * (hi - lo)


def band(ax, x, y, e, color, label):
    ax.plot(x, y, color=color, linewidth=1.2, label=label)
    ax.fill_between(x, y - e, y + e, color=color, alpha=0.25, linewidth=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cvdir", type=Path, help="directory holding the C-V archives")
    p.add_argument("dopingdir", type=Path, help="directory holding the doping maps")
    args = p.parse_args()

    width_inch = WIDTH_MM / 25.4
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(width_inch, width_inch * ASPECT),
                                     dpi=300)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.90, wspace=0.25)
    for ax, label in zip((ax_a, ax_b), "ab"):
        ax.text(-0.15, 1.05, label, transform=ax.transAxes, fontweight="bold",
                fontsize=8, va="bottom", ha="right")

    for s in SENSORS:
        scaled = "" if "Sensor 3" in s["label"] else ", scaled"
        v, inv, inv_sd = inv_c2_profile(args.cvdir / s["cv"])
        ax_a.plot(v, inv, color=s["color"], linewidth=1.2, label=s["label"].replace(")", scaled + ")"))

        z, dop, dop_sd = doping_profile(args.dopingdir / s["doping"])
        ax_b.plot(z, dop, color=s["color"], linewidth=1.2, label=s["label"])

    ax_a.set_xlim(0, 55)
    ax_a.set_ylim(0, 0.4)
    ax_a.set_xlabel("Bias voltage [V]", labelpad=2)
    ax_a.set_ylabel(r"$1/C^2$ [fF$^{-2}$]", labelpad=2)

    ax_b.set_xlim(90, 320)
    ax_b.set_ylim(0, 10)
    ax_b.set_xlabel("Depth [\u00b5m]", labelpad=2)
    ax_b.set_ylabel(r"Doping concentration [$\times 10^{11}$ cm$^{-3}$]", labelpad=2)

    for ax in (ax_a, ax_b):
        ax.legend(loc="upper left", fontsize=6, handlelength=1.2,
                  labelspacing=0.4, borderaxespad=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", top=False, right=False)

    plt.savefig("../figure/Methods_CV_Doping.pdf", dpi=300, transparent=True)
    plt.savefig("../figure/Methods_CV_Doping.jpg", dpi=300, transparent=True)
    print("wrote Methods_CV_Doping.pdf and .jpg")


if __name__ == "__main__":
    main()
