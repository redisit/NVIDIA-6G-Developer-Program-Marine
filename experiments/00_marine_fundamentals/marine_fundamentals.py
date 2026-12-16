"""Experiment 0: radio fundamentals over the sea.

Pure NumPy/Matplotlib (no GPU), runs anywhere including Google Colab:
    python experiments/00_marine_fundamentals/marine_fundamentals.py

Produces four figures in images/ and prints the numbers quoted in the README:
  1. Free-space path loss for the cellular bands used at sea.
  2. Two-ray model over sea water (direct path + sea-surface reflection).
  3. Radio horizon vs antenna heights (4/3 earth radius).
  4. Echo delay vs extra path length, against the OFDM cyclic prefix.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)

C = 299_792_458.0
EPS0 = 8.854187817e-12
K_B = 1.380649e-23

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.dpi": 110, "savefig.bbox": "tight",
})


def fspl_db(d_m, f_hz):
    return 20 * np.log10(4 * np.pi * d_m * f_hz / C)


# --- 1. FSPL for maritime-relevant bands -------------------------------------
bands = {"700 MHz": 0.7e9, "1.8 GHz": 1.8e9, "2.65 GHz": 2.65e9, "3.5 GHz": 3.5e9,
         "28 GHz": 28e9}
print("FSPL at 1 km and 10 km:")
for name, f in bands.items():
    print(f"  {name:>8}: λ = {C / f * 100:6.2f} cm, FSPL(1 km) = {fspl_db(1e3, f):6.2f} dB, "
          f"FSPL(10 km) = {fspl_db(1e4, f):6.2f} dB")

d = np.logspace(2, np.log10(3e4), 400)
fig, ax = plt.subplots(figsize=(8, 4.8))
for (name, f), col in zip(bands.items(), SERIES):
    ax.semilogx(d / 1e3, fspl_db(d, f), color=col, lw=2, label=name)
ax.invert_yaxis()
ax.set_xlabel("Distance (km)")
ax.set_ylabel("Free-space path loss (dB)")
ax.set_title("Free-space path loss for bands used at sea", loc="left", fontweight="bold")
ax.legend(frameon=False, ncol=2)
fig.savefig(IMG / "f1_fspl_maritime_bands.png")
plt.close(fig)

# --- 2. Two-ray model over sea water -----------------------------------------
F, H_BS, H_SHIP = 2.65e9, 35.0, 3.0          # same as experiment 05
EPS_R, SIGMA = 70.0, 5.0                      # sea water (same as the RT scene)
lam = C / F
eps_c = EPS_R - 1j * SIGMA / (2 * np.pi * F * EPS0)


def gamma(psi, pol):
    """Fresnel reflection coefficient of the sea for grazing angle psi."""
    root = np.sqrt(eps_c - np.cos(psi) ** 2)
    if pol == "V":
        return (eps_c * np.sin(psi) - root) / (eps_c * np.sin(psi) + root)
    return (np.sin(psi) - root) / (np.sin(psi) + root)


d = np.logspace(np.log10(50), np.log10(3e4), 4000)
r_dir = np.sqrt(d ** 2 + (H_BS - H_SHIP) ** 2)
r_ref = np.sqrt(d ** 2 + (H_BS + H_SHIP) ** 2)
psi = np.arctan((H_BS + H_SHIP) / d)
k = 2 * np.pi / lam
d_break = 4 * H_BS * H_SHIP / lam
print(f"\nTwo-ray model at {F / 1e9:.2f} GHz, BS {H_BS} m, ship {H_SHIP} m: "
      f"sea ε_c = {eps_c.real:.0f} - j{-eps_c.imag:.1f}, breakpoint 4·h1·h2/λ = "
      f"{d_break / 1e3:.2f} km")
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.semilogx(d / 1e3, -fspl_db(r_dir, F), color="#9c9c9c", ls="--", lw=1.6,
            label="Free space (direct path only)")
for pol, col in [("V", SERIES[0]), ("H", SERIES[1])]:
    e = np.exp(-1j * k * r_dir) / r_dir + gamma(psi, pol) * np.exp(-1j * k * r_ref) / r_ref
    pg = 20 * np.log10(np.abs(e) * lam / (4 * np.pi))
    ax.semilogx(d / 1e3, pg, color=col, lw=1.4, label=f"Two-ray over sea, {pol}-pol")
    for dk in (1e3, 5e3, 1e4):
        i = np.argmin(abs(d - dk))
        print(f"  {pol}-pol path gain at {dk / 1e3:4.0f} km: {pg[i]:7.1f} dB "
              f"(free space {-fspl_db(r_dir[i], F):7.1f} dB)")
ax.axvline(d_break / 1e3, color=AXIS, lw=1)
ax.text(d_break / 1e3 * 1.05, -60, f"breakpoint\n{d_break / 1e3:.1f} km", color=INK2,
        fontsize=10, va="top")
ax.set_ylim(-170, -50)
ax.set_xlabel("Distance (km)")
ax.set_ylabel("Path gain (dB)")
ax.set_title("The sea is a mirror: two-ray propagation at 2.65 GHz", loc="left",
             fontweight="bold")
ax.legend(frameon=False, loc="lower left")
fig.savefig(IMG / "f2_two_ray_sea.png")
plt.close(fig)

# --- 3. Radio horizon --------------------------------------------------------
print("\nRadio horizon (4/3 earth): d = 4.12 (√h1 + √h2) km")
h_bs = np.linspace(5, 120, 200)
fig, ax = plt.subplots(figsize=(8, 4.8))
for h_rx, col in zip([1.5, 3.0, 10.0, 25.0], SERIES):
    ax.plot(h_bs, 4.12 * (np.sqrt(h_bs) + np.sqrt(h_rx)), color=col, lw=2,
            label=f"vessel antenna {h_rx:g} m")
for h1, h2 in [(35, 3), (35, 10), (100, 3)]:
    print(f"  BS {h1:3d} m, vessel {h2:2d} m -> {4.12 * (np.sqrt(h1) + np.sqrt(h2)):5.1f} km")
ax.set_xlabel("Base-station antenna height (m)")
ax.set_ylabel("Radio horizon (km)")
ax.set_title("How far a coastal site can see", loc="left", fontweight="bold")
ax.legend(frameon=False)
fig.savefig(IMG / "f3_radio_horizon.png")
plt.close(fig)

# --- 4. Echo delay vs cyclic prefix ------------------------------------------
print("\nNR normal cyclic prefix (7% of the symbol) and the path-length it covers:")
extra = np.linspace(0, 8000, 400)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(extra / 1e3, extra / C * 1e6, color=INK, lw=2, label="echo delay = Δd / c")
for scs, col in zip([15e3, 30e3, 60e3], SERIES):
    cp = 144 / (2048 * scs)
    print(f"  SCS {scs / 1e3:4.0f} kHz: CP {cp * 1e6:5.2f} µs <-> {cp * C:6.0f} m extra path")
    ax.axhline(cp * 1e6, color=col, lw=1.6, ls="--",
               label=f"cyclic prefix, {scs / 1e3:.0f} kHz SCS ({cp * 1e6:.2f} µs)")
ax.scatter([10e-6 * C / 1e3], [10], s=80, color="#ec4647", zorder=5)
ax.annotate("land echo found in\nexperiment 05 (≈10 µs)", xy=(10e-6 * C / 1e3, 10),
            xytext=(4.4, 6.5), fontsize=10.5, arrowprops=dict(arrowstyle="-", color=INK2))
print(f"  a 10 µs echo = {10e-6 * C:.0f} m of extra path")
ax.set_xlabel("Extra path length of the echo (km)")
ax.set_ylabel("Excess delay (µs)")
ax.set_ylim(0, 27)
ax.set_title("Coastline echoes can outrun the cyclic prefix", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left", fontsize=10)
fig.savefig(IMG / "f4_echo_vs_cyclic_prefix.png")
plt.close(fig)

# --- 5. Uplink link budget (numbers used in experiment 05) -------------------
B, NF, P_UE, N_RE = 100e6, 5.0, 23.0, 273 * 12
n_dbm = 10 * np.log10(K_B * 290 * B / 1e-3)
n_re = -174 + 10 * np.log10(30e3) + NF
p_re = P_UE - 10 * np.log10(N_RE)
print(f"\nThermal noise kTB over {B / 1e6:.0f} MHz: {n_dbm:.1f} dBm "
      f"(+{NF:.0f} dB NF -> {n_dbm + NF:.1f} dBm)")
print(f"Per resource element: UE {P_UE:.0f} dBm / {N_RE} RE = {p_re:.1f} dBm, "
      f"noise {n_re:.1f} dBm -> SNR_RE = {p_re - n_re:.1f} dB + path gain")
for pg in (-100, -103, -108):
    s = p_re - n_re + pg
    print(f"  path gain {pg} dB -> SNR {s:5.1f} dB, Shannon bound over 100 MHz "
          f"{B * np.log2(1 + 10 ** (s / 10)) / 1e6:6.0f} Mbps")
print(f"\nFigures written to {IMG.relative_to(ROOT)}/")
