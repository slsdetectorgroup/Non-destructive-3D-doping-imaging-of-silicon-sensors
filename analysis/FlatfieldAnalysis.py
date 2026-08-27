#!/usr/bin/env python3
"""
Fig3.py -- Figure 3: a microscopic doping anomaly and its effect on charge collection.

    a  doping concentration of Sensor 4 at 200 um depth, anomaly marked
    b  summed flat-field signal of the same sensor, zoomed to the anomaly
    c  pixel spectra of the anomaly core, its periphery and unaffected pixels

Reads from the data repository

    derived/sensor4_doping.npy                  (NY, NX, n_depth) [cm^-3]
    flatfield_spectrum/sensor4_summedsignal.npy (NY, NX) [ADU]
    flatfield_spectrum/sensor4_spectrum.npy     (NX_roi, NY_roi, n_adu) [counts]

and writes Fig3_MicroscopicAnomalies.pdf and .jpg.

    python Fig3.py /path/to/DataRepo

Requires numpy and matplotlib.
"""

import argparse
from pathlib import Path

import matplotlib.gridspec as gridspec  # noqa: F401  (kept for fig.add_gridspec)
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# --- what is shown ---------------------------------------------------------
DEPTH_UM, DEPTH_STEP = 200, 10            # depth of the doping slice in panel a
CROP = (50, 350)                          # displayed pixel range, both axes
ROI = (315, 285, 15, 15)                  # anomaly region: x, y, width, height
PITCH_UM = 25.0

# --- flat-field spectra ----------------------------------------------------
SPECTRUM_ORIGIN = (150, 150)              # pixel of element [0, 0] of the cube
ADU_RANGE, REBIN = (-15000., 15000.), 5   # cube binning and rebinning factor
OUT_SPOT = [(322, 290), (322, 292), (321, 291), (324, 291)]
IN_SPOT = [(323, 290), (323, 291), (323, 292), (322, 291)]
NORMAL = [(318, 286), (328, 286), (318, 296), (328, 296)]

# --- style -----------------------------------------------------------------
WIDTH_MM, ASPECT = 170.0, 0.28
FONT_COLOR = "#333333"
ZOOM_COLOR = "#888888ff"
COLOR_IN, COLOR_NORMAL, COLOR_OUT = "#482878", "#20908C", "#E69F00"
GAP_AB, GAP_BC = 0.35, 0.5                # spacing between the panels

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.5,
    "text.color": FONT_COLOR,
    "axes.labelcolor": FONT_COLOR,
    "xtick.color": FONT_COLOR,
    "ytick.color": FONT_COLOR,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "axes.unicode_minus": False,
    "mathtext.fontset": "stixsans",
})


def scalebar(ax, x, y, length_um, label, pad, halo):
    """Horizontal scale bar of the given physical length, in pixel coordinates."""
    n = length_um / PITCH_UM
    ax.plot([x, x + n], [y, y], color="white", solid_capstyle="butt", linewidth=1.5,
            path_effects=[pe.withStroke(linewidth=halo, foreground="#00000080")])
    ax.text(x + n / 2, y + pad, label, color="white", fontsize=6, ha="center",
            va="bottom", fontweight="bold",
            path_effects=[pe.withStroke(linewidth=1.5, foreground="#00000080")])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datarepo", type=Path, help="root of the data repository")
    args = p.parse_args()

    lo, hi = CROP
    extent = [lo, hi, lo, hi]

    # --- panel a: doping slice, in units of 1e11 cm^-3 ---------------------
    doping = np.load(args.datarepo / "derived" / "sensor4_doping.npy", mmap_mode="r")
    slice_a = doping[lo:hi, lo:hi, DEPTH_UM // DEPTH_STEP] / 1e11
    slice_a = np.where(slice_a > 0, slice_a, np.nan)

    # --- panel b: summed flat-field signal, in units of 1e10 ADU ----------
    signal = np.load(args.datarepo / "flatfield" / "sensor4_summedsignal.npy")
    slice_b = signal[lo:hi, lo:hi] / 1e10

    # --- panel c: mean spectrum of each pixel group -----------------------
    cube = np.load(args.datarepo / "flatfield" / "sensor4_spectrum.npy",
                   mmap_mode="r")
    x0, y0 = SPECTRUM_ORIGIN
    edges = np.linspace(*ADU_RANGE, cube.shape[2] // REBIN + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def spectrum(pixels):
        s = np.mean([cube[x - x0, y - y0] for x, y in pixels], axis=0)
        return s.reshape(-1, REBIN).sum(1)

    spec_out, spec_in, spec_normal = map(spectrum, (OUT_SPOT, IN_SPOT, NORMAL))

    # --- canvas ------------------------------------------------------------
    width_inch = WIDTH_MM / 25.4
    fig = plt.figure(figsize=(width_inch, width_inch * ASPECT), dpi=300)
    gs = fig.add_gridspec(1, 5, figure=fig, left=0.05, right=0.98, top=0.95,
                          bottom=0.1, wspace=0.0,
                          width_ratios=[1, GAP_AB, 1, GAP_BC, 1.2])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in (0, 2, 4))
    for ax, label in zip((ax_a, ax_b, ax_c), "abc"):
        ax.text(-0.15, 1.05, label, transform=ax.transAxes, fontsize=8,
                fontweight="bold", va="bottom", ha="right", color="black")

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#F0F0F0", alpha=1.0)

    # --- panels a and b ----------------------------------------------------
    im_a = ax_a.imshow(slice_a, origin="lower", extent=extent, cmap=cmap,
                       vmin=2, vmax=5)
    cax_a = make_axes_locatable(ax_a).append_axes("right", size="5%", pad=0.06)
    cb_a = plt.colorbar(im_a, cax=cax_a)
    cb_a.set_ticks([2, 3, 4, 5])
    cb_a.outline.set_linewidth(0.5)
    cb_a.set_label(r"Doping Concentration [$\times 10^{11}$ cm$^{-3}$]", fontsize=6)

    im_b = ax_b.imshow(slice_b, origin="lower", extent=extent, cmap=cmap)
    cax_b = make_axes_locatable(ax_b).append_axes("right", size="5%", pad=0.06)
    cb_b = plt.colorbar(im_b, cax=cax_b)
    cb_b.outline.set_linewidth(0.5)
    cb_b.set_label(r"Summed Signal [$\times 10^{10}$ ADU]", fontsize=6)

    roi_x, roi_y, roi_w, roi_h = ROI
    ax_b.set_xlim(roi_x, roi_x + roi_w)
    ax_b.set_ylim(roi_y, roi_y + roi_h)

    ax_a.text(0.02, 0.98, "Sensor 4", transform=ax_a.transAxes, fontsize=7,
              ha="left", va="top", color="white", fontweight="bold",
              path_effects=[pe.withStroke(linewidth=1.5, foreground="#00000044")])
    for ax in (ax_a, ax_b):
        ax.set_xticks([])
        ax.set_yticks([])
    scalebar(ax_a, 65, 65, 1000., "1 mm", pad=4, halo=3.0)
    scalebar(ax_b, roi_x + 0.75, roi_y + 0.75, 100., "100 \u00b5m", pad=0.5, halo=4.0)

    # --- zoom-in cue between a and b ---------------------------------------
    ax_a.add_patch(Rectangle((roi_x, roi_y), roi_w, roi_h, linewidth=1.2,
                             edgecolor=ZOOM_COLOR, linestyle=":", facecolor="none",
                             zorder=10))
    for spine in ax_b.spines.values():
        spine.set_edgecolor(ZOOM_COLOR)
        spine.set_linestyle(":")
        spine.set_linewidth(1.2)
    for corner in (0, 1):                 # bottom-right and top-right of the ROI
        con = ConnectionPatch(xyA=(roi_x + roi_w, roi_y + corner * roi_h),
                              coordsA=ax_a.transData, xyB=(0, corner),
                              coordsB=ax_b.transAxes, color=ZOOM_COLOR,
                              linestyle=":", linewidth=1.0)
        con.set_zorder(1)                 # under the colorbar of panel a
        fig.add_artist(con)
    ax_a.set_zorder(0)
    cax_a.set_zorder(5)

    # --- panel c -----------------------------------------------------------
    for spec, color, label, z in ((spec_out, COLOR_OUT, "Anomaly periphery", 4),
                                  (spec_normal, COLOR_NORMAL, "Normal pixels", 3),
                                  (spec_in, COLOR_IN, "Anomaly core", 5)):
        ax_c.step(centers, spec, where="mid", color=color, label=label, zorder=z)
        ax_c.fill_between(centers, spec, step="mid", color=color,
                          alpha=0.20 if color == COLOR_OUT else 0.15, zorder=z)

    ax_c.set_yscale("log")
    ax_c.set_xlim(-200, 8000)
    floor = min(s[s > 0].min() for s in (spec_normal, spec_out, spec_in))
    ax_c.set_ylim(bottom=floor * 0.5, top=spec_normal.max() * 10.0)
    ax_c.set_xlabel("Pixel ADU", labelpad=2, fontsize=6)
    ax_c.set_ylabel("Counts", labelpad=2, fontsize=6)
    ax_c.legend(loc="upper left", fontsize=6, handlelength=1.5)

    axins = inset_axes(ax_c, width="40%", height="40%", loc="upper right",
                       borderpad=0.0)
    for spec, color in ((spec_normal, COLOR_NORMAL), (spec_out, COLOR_OUT)):
        axins.step(centers, spec, where="mid", color=color, linewidth=1.0)
        axins.fill_between(centers, spec, step="mid", color=color,
                           alpha=0.20 if color == COLOR_OUT else 0.15)
    axins.set_xlim(5000, 7000)
    axins.set_xticks([5000, 6000, 7000])
    inset = (centers >= 5000) & (centers <= 7000)
    axins.set_ylim(0, 1.2 * max(spec_normal[inset].max(), spec_out[inset].max()))
    axins.set_xlabel("Pixel ADU", fontsize=5, labelpad=1)
    axins.tick_params(axis="both", which="major", labelsize=5)

    for ax in (ax_c, axins):
        ax.tick_params(axis="both", which="both", direction="in", top=False,
                       right=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # --- align the height of panel c with the images and save --------------
    fig.canvas.draw()
    pos_a, pos_c = ax_a.get_position(), ax_c.get_position()
    ax_c.set_position([pos_c.x0, pos_a.y0, pos_c.width, pos_a.height])

    plt.savefig("../figure/Fig3_MicroscopicAnomaliesAndImpactedFlatfieldResponse.jpg", dpi=300, transparent=True)
    plt.savefig("../figure/Fig3_MicroscopicAnomaliesAndImpactedFlatfieldResponse.pdf", dpi=300, transparent=True)


if __name__ == "__main__":
    main()
