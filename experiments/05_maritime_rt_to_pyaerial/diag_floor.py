"""Error-floor diagnostic: per route point, MCS 2 @ Es/N0 10 dB, full channel vs only paths <= CP.

Reuses the setup part of pyaerial_rt_maritime.py (everything before section A), so
run it from the folder containing pyaerial_rt_maritime.py, rt_channels.npz and
aerial_small_caps.py (copied from experiments/common), inside the Aerial
container's pyaerial/notebooks folder with the pyAerial venv active:
    python3 diag_floor.py
"""
import numpy as np, cupy as cp, sys
sys.argv = [sys.argv[0], "rt_channels.npz", "/dev/null"]
src = open("pyaerial_rt_maritime.py").read().split("# ============ A.")[0]
exec(src)
Hcp = rt["H_cp"]; Hcp = Hcp / np.sqrt((np.abs(Hcp) ** 2).mean(axis=(1, 2), keepdims=True))
Hcp_gpu = cp.asarray(Hcp.astype(np.complex64))
N = 10
fail_full, fail_cp = np.zeros(n_pts), np.zeros(n_pts)
for p in range(n_pts):
    for s in range(N):
        fail_full[p] += not run_slot(2, s, lambda tx, si: freq_channel(tx, H_norm_gpu[p], 10.0))
        fail_cp[p] += not run_slot(2, s, lambda tx, si: freq_channel(tx, Hcp_gpu[p], 10.0))
bad = np.where(fail_full > 0)[0]
print("failing points (full channel):", bad.tolist(), "BLER", fail_full.sum() / (N * n_pts))
print("BLER with only paths <= CP:", fail_cp.sum() / (N * n_pts))
exc = rt["max_exc_ns"]; f = rt["p_beyond_cp"]
for p in bad:
    print(f"  {p}: failed {fail_full[p]:.0f}/{N}, max excess {exc[p]:.0f} ns, power >CP {f[p]*100:.1f}%")
ok = fail_full == 0
print(f"successful points: max excess median {np.median(exc[ok]):.0f} ns, power >CP median {np.median(f[ok])*100:.1f}%")
# power outside the 1/(2*SCS)=16.7 us window (Nyquist limit of DMRS comb-2)
np.save("diag_fail.npy", np.c_[fail_full, fail_cp])
