#!/usr/bin/env python3
"""
VdepFit.py -- Extended Data Fig. 1: pixel-wise full-depletion voltage.

    z_dep  ->  1/C^2  ->  ramp fit  x  plateau fit  ->  V_dep = intersection

    a  V_dep maps of the three JUNGFRAU-based sensors, on a common scale
    b  distribution of V_dep in each map

For every pixel the partially depleted regime is described by a straight line
1/C^2 = a*V + b and the fully depleted regime by a constant 1/C^2 = p; their
intersection is V_dep = (p - b) / a.  Both fits are unweighted ordinary least
squares (equal errors on 1/C^2), so their sufficient statistics are simple sums
over the bias axis and all pixels are solved in closed form at once.  The bias
axis is streamed in row blocks, matching the chunk layout of the archive.

Pixels whose fits exceed MAX_CHI2 per degree of freedom, the double-size pixels
at the chip boundaries and a margin of CROP_MARGIN pixels around the sensor edge
are excluded.  The maps are drawn on the physical pixel grid, so the double-size
pixels occupy twice the width of a normal one.

    python VdepFit.py /path/to/DataRepo/cv

Writes Ex_DepletionVoltage_Extended.pdf and .jpg.  Requires numpy, h5py and
matplotlib.
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import offset_copy

EPS0 = 8.854187e-12       # F/m
MAX_CHI2 = 1.5            # max residual sum of squares per d.o.f. of either fit
CROP_MARGIN = 15          # edge pixels excluded from the maps and the statistics
ROWS = 32                 # rows read per block (multiple of the 16-row chunk grid)
PITCH_MM = 75e-3          # JUNGFRAU pixel pitch
X_BORDERS = (255, 256, 511, 512, 767, 768)   # double-size columns between chips
Y_BORDERS = (255, 256)                       # and rows, for a two-row module

# Bias-voltage windows [V] used for the two fits of each dataset:
#   undep -- partially depleted ramp, 1/C^2 rising linearly with V
#   dep   -- fully depleted plateau, 1/C^2 constant
SENSORS = [
    dict(cv="sensor1_cv.h5", label="Sensor 1", sub="Wafer 1", color="#4C02A1",
         undep=(3, 13), dep=(25, 35)),
    dict(cv="sensor2_cv.h5", label="Sensor 2", sub="Wafer 2", color="#C45B4D",
         undep=(10, 20), dep=(45, 55)),
    dict(cv="sensor3_cv.h5", label="Sensor 3", sub="Wafer 3", color="#FAC205",
         undep=(10, 20), dep=(45, 55)),
]

# --- style -----------------------------------------------------------------
WIDTH_MM = 85 + 55        # 85 mm of maps plus 55 mm for the histogram
VDEP_MIN, VDEP_MAX = 13, 37
FONT_COLOR = "#333333"
LABEL_X, LABEL_Y = 0.985, 0.96     # axes coordinates of the corner annotation
LABEL_DY_PT = -8.5                 # line spacing of its second line [points]
FS_MAIN, FS_SUB = 7, 6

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
    "legend.frameon": False,
})


def chip_border_mask(ny, nx):
    """Double-size pixels at the JUNGFRAU chip boundaries (0 elsewhere)."""
    mask = np.zeros((ny, nx), dtype=bool)
    if nx != 1024:                       # MOENCH: single chip, nothing to mask
        return mask
    for x in X_BORDERS:
        mask[:, x] = True
    if ny == 512:                        # two chip rows
        for y in Y_BORDERS:
            mask[y, :] = True
    return mask


def pixel_grid(n, borders):
    """Cumulative pixel edges [mm], the boundary pixels being twice as wide."""
    widths = np.full(n, PITCH_MM)
    widths[list(b for b in borders if b < n)] *= 2
    return np.concatenate(([0.], np.cumsum(widths)))[CROP_MARGIN:-CROP_MARGIN]


def fit_vdep(path, undep, dep):
    """Pixel-wise V_dep [V]; pixels failing the fit quality cuts are set to 0."""
    with h5py.File(path, "r") as f:
        bias = f["bias_voltage"][:].astype(np.float64)
        n_bias, ny, nx = f["depletion_depth"].shape
        eps_a = float(f.attrs["epsilon_r_silicon"]) * EPS0 \
            * (float(f.attrs["pixel_pitch_um"]) * 1e-6) ** 2
        # 1/C^2 [fF^-2] from the planar-capacitance model C = eps*A/z,
        # with z in um: (z*1e-6)^2 / eps_a^2 * 1e-30
        scale = 1e-42 / eps_a ** 2

        if not np.all(np.diff(bias) > 0):
            raise SystemExit(f"{path}: bias_voltage is not strictly increasing")
        s1 = slice(np.searchsorted(bias, undep[0], side="left"),
                   np.searchsorted(bias, undep[1], side="right"))
        s2 = slice(np.searchsorted(bias, dep[0], side="left"),
                   np.searchsorted(bias, dep[1], side="right"))
        x0 = 0.5 * (undep[0] + undep[1])          # centred for conditioning
        dx = bias[s1] - x0

        shape = (ny, nx)
        n1 = np.zeros(shape, np.int32)
        n2 = np.zeros(shape, np.int32)
        Sx, Sxx, Sy, Sxy, Syy, Ty, Tyy = (np.zeros(shape) for _ in range(7))

        # --- 1) single pass over the bias axis, accumulating both fits ---
        for y0 in range(0, ny, ROWS):
            sl = slice(y0, min(y0 + ROWS, ny))
            z = f["depletion_depth"][:, sl, :].astype(np.float64)
            good = np.isfinite(z) & (z > 0)       # 0 marks masked/dead pixels
            inv = np.square(z, out=z)             # z is not needed any more
            inv *= scale
            inv[~good] = 0.0

            g1, y1 = good[s1], inv[s1]            # ramp: 1/C^2 = a*V + b
            n1[sl] += g1.sum(0, dtype=np.int32)
            Sx[sl] += np.einsum("kij,k->ij", g1, dx)
            Sxx[sl] += np.einsum("kij,k->ij", g1, dx * dx)
            Sy[sl] += y1.sum(0)
            Sxy[sl] += np.einsum("kij,k->ij", y1, dx)
            Syy[sl] += np.einsum("kij,kij->ij", y1, y1)

            g2, y2 = good[s2], inv[s2]            # plateau: 1/C^2 = p
            n2[sl] += g2.sum(0, dtype=np.int32)
            Ty[sl] += y2.sum(0)
            Tyy[sl] += np.einsum("kij,kij->ij", y2, y2)
            del z, good, inv, g1, y1, g2, y2

    # --- 2) closed-form least squares for every pixel ---
    N1, N2 = n1.astype(float), n2.astype(float)
    det = N1 * Sxx - Sx ** 2
    ok = (n1 > 2) & (n2 > 1) & (det > 0)
    slope = (N1 * Sxy - Sx * Sy) / np.where(ok, det, 1.)
    icpt = (Sy - slope * Sx) / np.where(N1 > 0, N1, 1.)
    plateau = Ty / np.where(N2 > 0, N2, 1.)
    chi1 = np.maximum(Syy - slope * Sxy - icpt * Sy, 0.)      # residual sums
    chi2 = np.maximum(Tyy - Ty * plateau, 0.)                 # of squares
    ok &= (chi1 <= MAX_CHI2 * (N1 - 2)) & (chi2 <= MAX_CHI2 * (N2 - 1)) \
        & (slope != 0)

    vdep = np.zeros(shape)
    np.divide(plateau - icpt, slope, out=vdep, where=ok)
    vdep = np.where(ok, vdep + x0, 0.).astype(np.float32)
    vdep[chip_border_mask(ny, nx)] = 0.
    return vdep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cvdir", type=Path, help="directory holding the C-V archives")
    args = p.parse_args()

    maps, heights = [], []
    for s in SENSORS:
        vdep = fit_vdep(args.cvdir / s["cv"], s["undep"], s["dep"])
        heights.append(vdep.shape[0])
        data = vdep[CROP_MARGIN:-CROP_MARGIN, CROP_MARGIN:-CROP_MARGIN]
        data = np.where(data > 0, data, np.nan)
        maps.append(data)

        v = data[(data > VDEP_MIN) & (data < VDEP_MAX)]
        print(f"{s['label']}: {np.isfinite(data).mean():.2%} of pixels fitted, "
              f"V_dep mean {v.mean():.2f} V, sigma {v.std():.2f} V")

    # --- canvas: maps of fixed physical size, colorbar, square histogram ---
    nx = maps[0].shape[1] + 2 * CROP_MARGIN
    map_width_mm = 85 * 0.83
    map_height_mm = map_width_mm * sum(heights) / nx
    margin_y_mm = 2.0
    fig_height_mm = map_height_mm + 2 * margin_y_mm

    fig = plt.figure(figsize=(WIDTH_MM / 25.4, fig_height_mm / 25.4), dpi=300)
    gs_maps = fig.add_gridspec(
        nrows=len(SENSORS), ncols=1,
        left=2.0 / WIDTH_MM, right=(2.0 + map_width_mm) / WIDTH_MM,
        bottom=margin_y_mm / fig_height_mm,
        top=(margin_y_mm + map_height_mm) / fig_height_mm,
        hspace=0.0, height_ratios=heights)
    axes = [fig.add_subplot(gs_maps[i]) for i in range(len(SENSORS))]

    cax = fig.add_axes([(3.0 + map_width_mm + 2.0) / WIDTH_MM, 0.05,
                        2.5 / WIDTH_MM, 0.9])

    hist_size_mm = 38.0
    ax_hist = fig.add_axes([(85 + 2.0 + 2.5 + 8.0) / WIDTH_MM,
                            (fig_height_mm - hist_size_mm) / 2.0 / fig_height_mm,
                            hist_size_mm / WIDTH_MM,
                            hist_size_mm / fig_height_mm])

    axes[0].text(0.0, 1.0, "a", transform=axes[0].transAxes, fontweight="bold",
                 fontsize=8, va="bottom", ha="right")
    ax_hist.text(-0.15, 1.05, "b", transform=ax_hist.transAxes, fontweight="bold",
                 fontsize=8, va="bottom", ha="right")

    # --- panel a: the three maps on a common colour scale ---
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad(color="#F0F0F0", alpha=1.0)
    stroke = [pe.withStroke(linewidth=1.5, foreground="#00000044")]
    x_grid = pixel_grid(nx, X_BORDERS)

    for ax, s, data, ny in zip(axes, SENSORS, maps, heights):
        ax.set_aspect("equal")
        ax.axis("off")
        mesh = ax.pcolormesh(x_grid, pixel_grid(ny, Y_BORDERS), data, cmap=cmap,
                             shading="flat", rasterized=True,
                             vmin=VDEP_MIN, vmax=VDEP_MAX)

        ax.text(LABEL_X, LABEL_Y, s["label"], transform=ax.transAxes,
                color="white", fontsize=FS_MAIN, fontweight="bold",
                ha="right", va="top", path_effects=stroke, zorder=5)
        tr_sub = offset_copy(ax.transAxes, fig=fig, x=0, y=LABEL_DY_PT,
                             units="points")
        ax.text(LABEL_X, LABEL_Y, s["sub"], transform=tr_sub, color="white",
                fontsize=FS_SUB, ha="right", va="top", path_effects=stroke,
                zorder=5)

    ax, y_grid = axes[-1], pixel_grid(heights[-1], Y_BORDERS)
    x_sb, y_sb = x_grid[-1] - 15, y_grid[0] + 3
    ax.plot([x_sb, x_sb + 10], [y_sb, y_sb], color="white", lw=1.5)
    ax.text(x_sb + 5, y_sb + 1.5, "1 cm", color="white", ha="center",
            va="bottom", fontsize=7, path_effects=stroke)

    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r"Depletion Voltage [V]", fontsize=7, labelpad=5)
    cbar.set_ticks(np.arange(15, 40, 5))
    cbar.ax.tick_params(labelsize=6, length=2, width=0.5)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor(FONT_COLOR)

    # --- panel b: the corresponding distributions ---
    for s, data in zip(SENSORS, maps):
        v = data[np.isfinite(data)]
        sel = v[(v > VDEP_MIN) & (v < VDEP_MAX)]
        label = (f"{s['label']}\n$\\mu={sel.mean():.1f}$, "
                 f"$\\sigma={sel.std():.1f}$ V")
        weights = np.ones_like(v) / len(v)
        ax_hist.hist(v, bins=60, range=(VDEP_MIN, VDEP_MAX), histtype="stepfilled",
                     alpha=0.5, color=s["color"], weights=weights, label=label)
        ax_hist.hist(v, bins=60, range=(VDEP_MIN, VDEP_MAX), histtype="step",
                     linewidth=1.0, color=s["color"], weights=weights)

    ax_hist.set_xlabel("Depletion Voltage [V]", labelpad=2)
    ax_hist.set_ylabel("Probability Density", labelpad=2)
    ax_hist.set_xlim(VDEP_MIN, VDEP_MAX)
    ax_hist.set_ylim(0, 0.25)
    ax_hist.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_hist.tick_params(axis="both", top=False, right=False)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.legend(loc="upper right", fontsize=6, handlelength=1.2,
                   handletextpad=0.4, labelspacing=0.8)

    plt.savefig("../figure/Ex_DepletionVoltage_Extended.pdf", dpi=300, transparent=True)
    plt.savefig("../figure/Ex_DepletionVoltage_Extended.jpg", dpi=300, transparent=True)
    print("wrote Ex_DepletionVoltage_Extended.pdf and .jpg")


if __name__ == "__main__":
    main()
