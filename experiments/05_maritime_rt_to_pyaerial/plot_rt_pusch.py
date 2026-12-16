"""Figure: maritime Sionna RT channels -> pyAerial PUSCH receiver.

Inputs:
    results  rt_pusch_results.npz from pyaerial_rt_maritime.py
             (default: rt_pusch_results.npz next to this script).
    area     optional area.npz of the scene (radio-map background used as a land
             mask; keys cand_xyz, maps_db, x0, y0, dx), given with --area or the
             AREA_NPZ environment variable. It belongs to the private scene and is
             not distributed; without it the land background is skipped.
Output: images/05_maritime_rt_pusch.png at the repo root (1600x900), or --out.

Usage:
    python3 plot_rt_pusch.py [results.npz] [--area area.npz] [--out figure.png]
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("results", nargs="?", default=str(HERE / "rt_pusch_results.npz"))
ap.add_argument("--area", default=os.environ.get("AREA_NPZ"),
                help="area.npz land-mask background (default: $AREA_NPZ, optional)")
ap.add_argument("--out", default=str(REPO / "images" / "05_maritime_rt_pusch.png"))
args = ap.parse_args()
AREA = Path(args.area) if args.area else None
OUT = Path(args.out)

SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
REF = "#9c9c9c"
CRIT = "#ec4647"
LAND = "#e9e4da"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

r = np.load(args.results)
if AREA is not None and AREA.is_file():
    area = np.load(AREA)
else:
    area = None
    print(f"[info] no area.npz ({AREA}); land background skipped")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
})
fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=SURFACE)
fig.text(0.04, 0.935, "Ray-traced maritime channels → 5G NR uplink receiver on GPU",
         fontsize=22, fontweight="bold", color=INK)
fig.text(0.04, 0.895, "Sionna RT (vessel route, 2.65 GHz) feeding the NVIDIA Aerial cuPHY "
         "PUSCH receiver via pyAerial · 100 MHz, 273 PRB, 1T2R · RTX PRO 2000 Blackwell",
         fontsize=13.5, color=INK2)

# --- Left panel: BLER vs Es/N0 ----------------------------------------------
ax = fig.add_axes([0.06, 0.12, 0.40, 0.66])
names = [str(n) for n in r["names"]]
style = {
    "AWGN": dict(color=REF, ls="--", label="AWGN (reference)"),
    "TDL-A 30 ns": dict(color=ORANGE, ls="-", label="3GPP TDL-A, 30 ns"),
    "Sionna RT maritime": dict(color=BLUE, ls="-", lw=2.6, label="Sionna RT maritime route"),
}
style["Sionna RT maritim"] = style["Sionna RT maritime"]  # name used in older result files
for n in names:
    st = dict(style[n]) if n in style else dict(
        color=AQUA, ls="-", label=f"3GPP TDL-A, {n.split()[-2]} ns (route delay spread)")
    b = r["bler_a"][names.index(n)]
    m = np.isfinite(b) & (b > 0)
    ax.semilogy(r["esno"][m], b[m], marker="o", ms=8, lw=st.pop("lw", 2.0),
                markeredgecolor=SURFACE, markeredgewidth=2, **st)
ax.axhline(0.1, color=AXIS, lw=1, zorder=0)
ax.text(-7.9, 0.112, "10% BLER", color=INK2, fontsize=11, va="bottom")
ax.set_xlim(-8.3, 10.3)
ax.set_ylim(0.004, 1.3)
ax.set_xlabel("Es/N0 (dB)")
ax.set_ylabel("Block error rate (MCS 2)")
ax.set_title("Error floor that standard channel models miss", loc="left", fontsize=15,
             fontweight="bold", color=INK, pad=26)
ax.text(0, 1.02, "BLER over all 152 route positions, each normalized to unit power",
        transform=ax.transAxes, fontsize=11.5, color=INK2)
ax.annotate("floor ≈ 4.6% = 7 of 152 positions\nthat fail at any SNR",
            xy=(6, 0.046), xytext=(2.6, 0.0105), fontsize=12, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
ax.legend(loc="lower left", frameon=False, fontsize=11.5, bbox_to_anchor=(0.0, 0.0))

# --- Right panel: map of the uplink PHY rate along the route -----------------
ax2 = fig.add_axes([0.55, 0.12, 0.40, 0.66])
ax2.grid(False)
if area is not None:
    cand = np.where((area["cand_xyz"] == r["bs_pos"]).all(axis=1))[0][0]
    pg = area["maps_db"][cand].astype(float)
    x0, y0, dx = float(area["x0"]), float(area["y0"]), float(area["dx"])
    ny, nx = pg.shape
    ext = [x0 / 1e3, (x0 + nx * dx) / 1e3, y0 / 1e3, (y0 + ny * dx) / 1e3]
    land = np.where(pg <= -299, 1.0, np.nan)
    ax2.imshow(land, origin="lower", extent=ext, cmap=ListedColormap([LAND]), zorder=0)
ax2.set_facecolor("#f4f8fc")
xy = r["ue_xy"] / 1e3
rate = r["rate_mbps"]
ok = r["best_mcs"] >= 0
sc = ax2.scatter(xy[ok, 0], xy[ok, 1], c=rate[ok], cmap=ListedColormap(SEQ), vmin=0,
                 vmax=260, s=60, edgecolors=SURFACE, linewidths=1.2, zorder=3)
ax2.scatter(xy[~ok, 0], xy[~ok, 1], marker="X", s=130, color=CRIT, edgecolors=SURFACE,
            linewidths=1.2, zorder=4, label="link fails (no MCS ≤ 10% BLER)")
bs = r["bs_pos"] / 1e3
ax2.scatter([bs[0]], [bs[1]], marker="^", s=170, color=INK, zorder=5,
            label="serving site (model)")
ax2.set_xlim(-2.6, 2.4)
ax2.set_ylim(-1.3, 3.3)
ax2.set_aspect("equal")
ax2.set_xlabel("km east")
ax2.set_ylabel("km north")
ax2.set_title("Uplink PHY rate along the vessel route", loc="left", fontsize=15,
              fontweight="bold", color=INK, pad=26)
ax2.text(0, 1.02, "Link budget from ray-traced path gain · UE 23 dBm · best MCS with "
         "BLER ≤ 10%", transform=ax2.transAxes, fontsize=11.5, color=INK2)
fail_xy = xy[~ok].mean(axis=0)
ax2.annotate("~10 µs land echo (−13 dB)\nlonger than the 2.3 µs cyclic\n"
             "prefix → channel estimation fails", xy=fail_xy, xytext=(0.15, -1.15),
             fontsize=11.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
cb = fig.colorbar(sc, ax=ax2, fraction=0.04, pad=0.02)
cb.set_label("Mbps (if every slot were uplink)", color=INK2)
cb.outline.set_visible(False)
ax2.legend(loc="upper left", frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=11)

fig.text(0.04, 0.03, f"Median uplink PHY rate {np.median(rate):.0f} Mbps · 152 positions · "
         "frequency-domain channel per RE; out-of-CP power counted as interference in the "
         "link budget", fontsize=11, color=INK2)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor=SURFACE)
print(f"-> {OUT}")
