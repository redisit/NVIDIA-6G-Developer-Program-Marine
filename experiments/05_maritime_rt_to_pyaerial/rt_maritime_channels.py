"""Stage 1: Sionna RT channels at the points of a vessel route (maritime scene, 2.65 GHz).

One base-station site (2 antennas, ULA lambda/2) serves the vessel positions of a
drive test (152 positions in the original study). For each position the CIR is
computed (Sionna RT, GPU), then the frequency response H[k, ant] on 3276 NR
subcarriers (273 PRB x 12, SCS 30 kHz, 100 MHz carrier, band n41). Reciprocity:
the uplink channel is the transpose of the downlink channel, so the base station
is placed as the transmitter in the ray tracer.

Inputs (in <scene_dir>):
    scene.xml  Mitsuba XML scene with sea and land meshes and Sionna radio
               materials assigned to them (loadable with sionna.rt.load_scene).
    meas.csv   Vessel route positions, CSV with a one-line header and columns
               x,y,rsrp: x and y in local metres in the scene's coordinate frame,
               rsrp = measured RSRP (only copied to the output for comparison).
The original coastal scene and drive-test route are private project data and are
NOT distributed with this repository; supply your own scene and route.

Environment:
    BS_POS="x,y,z"  base-station position in scene metres
                    (default -875.0,625.0,35.0, the site used in the original study).

Usage (on a GPU machine, inside your Sionna virtual environment):
    python rt_maritime_channels.py scene/ rt_channels.npz
"""
import os
import sys
import time

import mitsuba as mi

mi.set_variant("cuda_ad_mono_polarized")

import numpy as np  # noqa: E402
from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene  # noqa: E402

scene_dir = sys.argv[1] if len(sys.argv) > 1 else "scene"
out = sys.argv[2] if len(sys.argv) > 2 else "rt_channels.npz"

FC = 2.65e9                 # centre of the 2600 band in the scene
SCS, N_SC = 30e3, 273 * 12  # numerology 1, 100 MHz
# site with the best median path gain to the route (overridable via env BS_POS="x,y,z")
BS_POS = [float(v) for v in os.environ.get("BS_POS", "-875.0,625.0,35.0").split(",")]
UE_H = 3.0                  # antenna height on the vessel (same as the radio map study)
C = 299_792_458.0

meas = np.loadtxt(f"{scene_dir}/meas.csv", delimiter=",", skiprows=1)
ue_xy = meas[:, :2]
n_ue = len(ue_xy)

t0 = time.time()
sc = load_scene(f"{scene_dir}/scene.xml", merge_shapes=True)
sc.frequency = FC
sc.tx_array = PlanarArray(num_rows=1, num_cols=2, vertical_spacing=0.5,
                          horizontal_spacing=0.5, pattern="iso", polarization="V")
sc.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
sc.add(Transmitter("bs", position=BS_POS))
for i, (x, y) in enumerate(ue_xy):
    sc.add(Receiver(f"ue{i}", position=[float(x), float(y), UE_H]))
print(f"scene + {n_ue} receiver: {time.time() - t0:.2f} s")

solver = PathSolver()
t0 = time.time()
paths = solver(sc, max_depth=6, samples_per_src=10**7, los=True,
               specular_reflection=True, diffuse_reflection=False, refraction=True)
a, tau = paths.cir(out_type="numpy", normalize_delays=False)
print(f"path solver: {time.time() - t0:.2f} s, a{a.shape}, tau{tau.shape}")
# a: [rx, rx_ant, tx, tx_ant, path, time]; tau: [rx, tx, path] (synthetic array)
a = a[:, 0, 0, :, :, 0]          # [ue, bs_ant, path]
tau = tau[:, 0, :]               # [ue, path]

f_k = (np.arange(N_SC) - N_SC // 2) * SCS   # baseband offset of each subcarrier
H = np.zeros((n_ue, N_SC, 2), np.complex64)
H_cp = np.zeros_like(H)          # diagnostic: only paths with excess delay <= CP
gain_db = np.full(n_ue, -np.inf)
n_paths = np.zeros(n_ue, int)
ds_ns = np.full(n_ue, np.nan)
k_db = np.full(n_ue, np.nan)
los = np.zeros(n_ue, bool)
max_exc_ns = np.full(n_ue, np.nan)
p_beyond_cp = np.zeros(n_ue)  # fraction of path power with excess delay > CP
CP_S = 144 / (2048 * SCS)       # normal CP = 7% of a symbol; numerology 1 = 2.34 us
dist = np.linalg.norm(np.c_[ue_xy - BS_POS[:2], np.full(n_ue, UE_H - BS_POS[2])], axis=1)

for i in range(n_ue):
    p = (np.abs(a[i]) ** 2).mean(axis=0)     # power per path (averaged over antennas)
    v = p > 0
    if not v.any():
        continue
    ti, ai, pi = tau[i, v], a[i][:, v], p[v]
    t_rel = ti - ti.min()
    H[i] = (ai[None, :, :] * np.exp(-2j * np.pi * f_k[:, None, None] * t_rel[None, None, :])
            ).sum(axis=2)
    m = t_rel <= CP_S
    H_cp[i] = (ai[None, :, m] * np.exp(-2j * np.pi * f_k[:, None, None] * t_rel[None, None, m])
               ).sum(axis=2)
    gain_db[i] = 10 * np.log10(pi.sum())
    n_paths[i] = v.sum()
    mu = (pi * t_rel).sum() / pi.sum()
    ds_ns[i] = np.sqrt((pi * (t_rel - mu) ** 2).sum() / pi.sum()) * 1e9
    los[i] = abs(ti.min() - dist[i] / C) < 1e-9
    max_exc_ns[i] = t_rel.max() * 1e9
    p_beyond_cp[i] = pi[t_rel > CP_S].sum() / pi.sum()
    first = np.argmin(ti)
    k_db[i] = 10 * np.log10(pi[first] / max(pi.sum() - pi[first], 1e-30))

ok = np.isfinite(gain_db)
print(f"{ok.sum()}/{n_ue} points have paths; LoS {los.sum()}, "
      f"path gain median {np.median(gain_db[ok]):.1f} dB "
      f"[{gain_db[ok].min():.1f} .. {gain_db[ok].max():.1f}], "
      f"delay spread median {np.nanmedian(ds_ns):.0f} ns (max {np.nanmax(ds_ns):.0f}), "
      f"paths/point median {np.median(n_paths[ok]):.0f}")
print(f"max excess delay median {np.nanmedian(max_exc_ns):.0f} ns; CP {CP_S*1e9:.0f} ns; "
      f"power beyond CP: median {np.median(p_beyond_cp)*100:.1f}%, max {p_beyond_cp.max()*100:.1f}%")
np.savez_compressed(out, H=H, H_cp=H_cp, gain_db=gain_db, n_paths=n_paths, ds_ns=ds_ns, k_db=k_db,
                    los=los, dist=dist, max_exc_ns=max_exc_ns, p_beyond_cp=p_beyond_cp, ue_xy=ue_xy, rsrp_meas=meas[:, 2],
                    bs_pos=np.array(BS_POS), fc=FC, scs=SCS)
print(f"-> {out}")
