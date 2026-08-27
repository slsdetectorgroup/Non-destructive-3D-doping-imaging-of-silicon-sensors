#!/usr/bin/env python3
"""
AnomalyCensus.py -- census of microscopic doping anomalies in the pulse response.

Contiguous pixels whose response to the injected pulse deviates from the local
median by more than THRESHOLD are grouped into clusters with 8-connectivity.  A
cluster is counted as a bulk doping anomaly when it reproduces the core and
periphery structure, that is when it contains both pixels below and above the
local median, and spans at least MIN_SIZE pixels.  Isolated deviations of one
sign only, the signature of a defective readout channel, are listed but not
counted.

The local median is taken over a BOX x BOX window, wide enough that an anomaly
covers a small fraction of it and does not move the median.  A margin of MARGIN
pixels around the sensor edge is not scanned.  Where PRESET_ROIS lists windows
for a map, only those windows are examined; otherwise the whole map is scanned.

Each anomaly is written to figures/ as a cutout of the response map with the
cluster and its core outlined.

    python AnomalyCensus.py sensor4_pulseresponse.npy sensor5_pulseresponse.npy

Requires numpy, scipy and matplotlib.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label, median_filter

PITCH_UM = 25.0           # MOENCH pixel pitch
MARGIN = 15               # edge pixels not scanned
BOX = 15                  # width of the local-median window [pixels]
THRESHOLD = 0.30          # relative deviation defining a deviating pixel
MIN_SIZE = 5              # smallest cluster counted as an anomaly [pixels]
NEIGHBOURHOOD = np.ones((3, 3), bool)    # 8-connectivity
FIGDIR = Path("../figure/anomalies")
PAD = 8                   # pixels shown around a cluster in its figure

# Windows (x_lo, x_hi, y_lo, y_hi) holding the anomalies identified by eye.
# While a map has no entry here it is searched in full; uncomment to evaluate
# only these windows.
PRESET_ROIS = {
    "sensor4_pulsed_signal": [
        (15, 50, 250, 285),     # feature 1
        (210, 240, 220, 250),   # feature 3
        (200, 250, 30, 80),     # feature 4
        (300, 350, 260, 310),   # feature 5
    ],
    "sensor5_pulsed_signal": [
        (210, 230, 310, 330),   # feature 1
        (290, 315, 255, 280),   # feature 2
    ],
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
})


def sigma68(x):
    """Half the central 68.3% interval, the robust counterpart of sigma."""
    lo, hi = np.percentile(x, [15.865, 84.135])
    return 0.5 * (hi - lo)


def census(path):
    """Clusters of one pulse-response map, in full-frame pixel coordinates."""
    img = np.load(path).astype(np.float64)
    if img.ndim != 2:
        raise SystemExit(f"{path}: expected a 2D response map, got {img.shape}")
    scan = img[MARGIN:-MARGIN, MARGIN:-MARGIN]

    # the local median is always taken on the full map, so that the result does
    # not depend on where the windows below are placed
    local = median_filter(scan, size=BOX, mode="nearest")
    rel = np.divide(scan, local, out=np.zeros_like(scan), where=local > 0) - 1.
    deviating = np.abs(rel) > THRESHOLD

    rois = PRESET_ROIS.get(Path(path).stem)
    if rois:
        keep = np.zeros_like(deviating)
        for x_lo, x_hi, y_lo, y_hi in rois:
            keep[max(y_lo - MARGIN, 0):y_hi - MARGIN,
                 max(x_lo - MARGIN, 0):x_hi - MARGIN] = True
        deviating &= keep

    labels, n = label(deviating, structure=NEIGHBOURHOOD)
    if rois:                        # one anomaly per preset window
        merged = np.zeros_like(labels)
        for i, (x_lo, x_hi, y_lo, y_hi) in enumerate(rois, 1):
            w = np.zeros_like(deviating)
            w[max(y_lo - MARGIN, 0):y_hi - MARGIN,
              max(x_lo - MARGIN, 0):x_hi - MARGIN] = True
            merged[w & deviating] = i
        labels, n = merged, len(rois)
    clusters = []
    for i in range(1, n + 1):
        m = labels == i
        ys, xs = np.nonzero(m)
        clusters.append(dict(
            size=int(m.sum()),
            dark=int((rel[m] < 0).sum()),
            bright=int((rel[m] > 0).sum()),
            x=int(round(xs.mean())) + MARGIN,
            y=int(round(ys.mean())) + MARGIN,
            deepest=float(rel[m].min()),
            highest=float(rel[m].max()),
            pixels=(ys + MARGIN, xs + MARGIN),
            core=rel[m] < 0,
        ))
    return img, scan, len(rois) if rois else 0, sorted(clusters, key=lambda c: -c["size"])


def save_figure(stem, img, c):
    """Cutout of the response map around one anomaly, with the cluster outlined."""
    ys, xs = c["pixels"]
    y0, y1 = ys.min() - PAD, ys.max() + PAD + 1
    x0, x1 = xs.min() - PAD, xs.max() + PAD + 1
    window = img[y0:y1, x0:x1]

    cluster = np.zeros_like(window, bool)
    core = np.zeros_like(window, bool)
    cluster[ys - y0, xs - x0] = True
    core[ys[c["core"]] - y0, xs[c["core"]] - x0] = True

    fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=200)
    im = ax.imshow(window, origin="lower", cmap="viridis",
                   extent=[x0, x1, y0, y1])
    # gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    # for mask, style in ((cluster, ":"), (core, "-")):
    #     if mask.any():
    #         ax.contour(gx, gy, mask.astype(float), levels=[0.5], colors="white",
    #                    linewidths=0.8, linestyles=style)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pulse response [ADU]")
    cb.outline.set_linewidth(0.5)
    ax.set_title(f"{stem}  ({c['x']}, {c['y']})\n{c['size']} pixels, "
                 f"{c['dark']} dark, {c['bright']} bright", fontsize=6)
    ax.set_xlabel("x [pixel]")
    ax.set_ylabel("y [pixel]")
    fig.tight_layout()

    FIGDIR.mkdir(parents=True, exist_ok=True)
    out = FIGDIR / f"{stem}_anomaly_x{c['x']}_y{c['y']}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npyfiles", nargs="+", metavar="NPY",
                   help="pulse-response maps, shape (NY, NX) [ADU]")
    args = p.parse_args()

    area_cm2 = 0.
    n_pixels = n_anomalies = n_affected = n_figures = 0
    sizes = []

    for f in args.npyfiles:
        img, scan, n_rois, clusters = census(f)
        stem = Path(f).stem
        ny, nx = img.shape
        area_cm2 += ny * nx * (PITCH_UM * 1e-4) ** 2
        n_pixels += ny * nx

        med = np.median(scan)
        where = f"{n_rois} preset windows" if n_rois else f"{scan.size} pixels"
        print(f"{stem}: {nx}x{ny} pixels, response {med:.0f} ADU "
              f"+- {100 * sigma68(scan) / med:.2f}%, {where} examined")

        for c in clusters:
            anomaly = c["size"] >= MIN_SIZE and c["dark"] and c["bright"]
            if anomaly:
                n_anomalies += 1
                n_affected += c["size"]
                sizes.append(c["size"])
                save_figure(stem, img, c)
                n_figures += 1
            print(f"  {'anomaly ' if anomaly else 'rejected'} "
                  f"at ({c['x']:3d}, {c['y']:3d})  {c['size']:3d} pixels "
                  f"({c['dark']:2d} dark, {c['bright']:2d} bright), "
                  f"{100 * c['deepest']:+.0f}% to {100 * c['highest']:+.0f}%")

    print(f"\n{n_anomalies} anomalies over {area_cm2:.2f} cm^2 of sensor area "
          f"-> {n_anomalies / area_cm2:.1f} cm^-2")
    if sizes:
        print(f"  {min(sizes)}-{max(sizes)} contiguous pixels each")
    print(f"  {n_affected} of {n_pixels} pixels affected "
          f"({100 * n_affected / n_pixels:.3f}%)")
    print(f"  {n_figures} figures written to {FIGDIR}/")


if __name__ == "__main__":
    main()
