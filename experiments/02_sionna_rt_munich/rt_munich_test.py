"""Sionna RT 2.x smoke test: path tracing + radio map in the built-in Munich scene.

Usage (inside your Sionna virtual environment):
    python rt_munich_test.py [cuda|llvm]
'cuda' = GPU (OptiX), 'llvm' = CPU. The Mitsuba variant must be selected BEFORE
importing sionna.rt, so each backend is run as a separate process.
"""
import sys
import time

import mitsuba as mi

backend = sys.argv[1] if len(sys.argv) > 1 else "cuda"
mi.set_variant(f"{backend}_ad_mono_polarized")

import numpy as np  # noqa: E402
from sionna.rt import (  # noqa: E402
    Camera,
    PathSolver,
    PlanarArray,
    RadioMapSolver,
    Receiver,
    Transmitter,
    load_scene,
    scene,
)

t = time.time()
sc = load_scene(scene.munich, merge_shapes=True)
sc.frequency = 3.5e9  # FR1 n78
sc.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="tr38901", polarization="V")
sc.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="dipole", polarization="V")
sc.add(Transmitter("tx", position=[8.5, 21, 27], display_radius=2))
sc.add(Receiver("rx", position=[45, 90, 1.5], display_radius=2))
sc.get("tx").look_at(sc.get("rx"))
print(f"[{mi.variant()}] load scene: {time.time() - t:.2f} s")

# --- Paths TX -> RX ---------------------------------------------------------
solver = PathSolver()
solver(sc, max_depth=5)  # warm-up (JIT kernel compilation)
t = time.time()
paths = solver(sc, max_depth=5, los=True, specular_reflection=True,
               diffuse_reflection=False, refraction=True)
a, tau = paths.cir(out_type="numpy", normalize_delays=False)  # absolute delays
dt = time.time() - t
# a: [rx, rx_ant, tx, tx_ant, path, time], tau: [rx, tx, path]
p_path = (np.abs(a) ** 2).sum(axis=(1, 3, 5))[0, 0]  # power per path
tau_p = tau[0, 0]
valid = p_path > 0  # empty path slots have zero power
gain_db = 10 * np.log10(p_path.sum()) if valid.any() else float("-inf")
dist = np.linalg.norm(np.array([45 - 8.5, 90 - 21, 1.5 - 27]))
print(f"paths: {valid.sum()} valid paths, path gain {gain_db:.1f} dB, "
      f"delay {tau_p[valid].min() * 1e9:.1f}-{tau_p[valid].max() * 1e9:.1f} ns "
      f"(theoretical LoS {dist / 3e8 * 1e9:.1f} ns), {dt:.2f} s")

# --- Radio map --------------------------------------------------------------
rm_solver = RadioMapSolver()
t = time.time()
rm = rm_solver(sc, max_depth=5, cell_size=(2.0, 2.0), samples_per_tx=10**6)
pg = rm.path_gain.numpy()[0]
dt = time.time() - t
covered = pg > 0
pg_db = 10 * np.log10(pg[covered])
print(f"radio map: grid {pg.shape}, coverage {covered.mean() * 100:.1f}% of cells, "
      f"path gain median {np.median(pg_db):.1f} dB, {dt:.2f} s")

# --- Render image -----------------------------------------------------------
if backend == "cuda":
    t = time.time()
    cam = Camera(position=[-250, 250, 500], look_at=[0, 0, 0])
    out = f"munich_radiomap_{backend}.png"
    sc.render_to_file(camera=cam, filename=out, radio_map=rm, rm_vmin=-120,
                      rm_vmax=-60, resolution=(960, 640), num_samples=128)
    print(f"render -> {out}: {time.time() - t:.2f} s")

try:
    import drjit as dr
    if backend == "cuda":
        import torch
        print(f"free VRAM after run: {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")
    dr.flush_malloc_cache()
except Exception:
    pass
