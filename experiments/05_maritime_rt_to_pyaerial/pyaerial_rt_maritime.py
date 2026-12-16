"""Stage 2: maritime Sionna RT channels -> cuPHY PUSCH receiver (pyAerial).

Input: rt_channels.npz from rt_maritime_channels.py (H[point, subcarrier, BS antenna]).
The channel is applied in the frequency domain per RE: y = H * x + n (static within
one slot; ISI from paths beyond the CP is not modelled, its power fraction is
reported in stage 1).

A. BLER vs Es/N0, MCS 2: AWGN, TDL-A 30 ns, TDL-A with the route delay spread
   (Sionna RT median), and the Sionna RT channel (slots cycle through the route
   points, 152 in the original study, each point normalized to unit mean power).
B. Link budget along the route: SINR per RE from the Sionna RT path gain (power
   beyond the CP counted as ISI), then the highest MCS
   with BLER <= 10% at each point -> uplink PHY rate.

Requires aerial_small_caps.py (from experiments/common) to be copied next to this
script, inside the Aerial container's pyaerial/notebooks folder.
Run inside the Aerial container with the pyAerial venv active:
    python3 pyaerial_rt_maritime.py rt_channels.npz rt_pusch_results.npz
"""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402

import aerial_small_caps  # noqa: E402,F401  (capacity patch, before pipelines are created)
from aerial.phy5g.channel_models import FadingChannel, TdlChannelConfig  # noqa: E402
from aerial.phy5g.config import (  # noqa: E402
    AerialPdschTxConfig, AerialPuschRxConfig, PdschConfig, PdschCwConfig,
    PdschUeConfig, PuschConfig, PuschUeConfig,
)
from aerial.phy5g.ldpc import get_mcs, get_tb_size, random_tb  # noqa: E402
from aerial.phy5g.pdsch import PdschTxPipelineFactory  # noqa: E402
from aerial.phy5g.pusch import PuschRxPipelineFactory  # noqa: E402
from aerial.pycuphy.types import PuschLdpcKernelLaunch  # noqa: E402
from aerial.util.cuda import CudaStream  # noqa: E402

inp = sys.argv[1] if len(sys.argv) > 1 else "rt_channels.npz"
out = sys.argv[2] if len(sys.argv) > 2 else "rt_pusch_results.npz"
rt = np.load(inp)
H_rt = rt["H"]                                   # [point, 3276, 2]
n_pts = H_rt.shape[0]
H_norm = H_rt / np.sqrt((np.abs(H_rt) ** 2).mean(axis=(1, 2), keepdims=True))
H_norm_gpu = cp.asarray(H_norm.astype(np.complex64))
fc = float(rt["fc"])
rng = cp.random.default_rng(7)

# --- Numerology & allocation (same as pyaerial_pusch_bler.py) ----------------
num_ofdm_symbols, fft_size, guard = 14, 4096, (410, 410)
num_slots_per_frame, slot_s = 20, 0.5e-3
num_tx_ant, num_rx_ant, cell_id = 1, 2, 41
rnti, scid, data_scid, layers, dmrs_ports, mcs_table = 1234, 0, 0, 1, 1, 0
start_prb, num_prbs, start_sym, num_symbols = 0, 273, 2, 12
dmrs_scrm_id, num_dmrs_cdm_grps_no_data = 41, 2
dmrs_syms = [0, 0, 1] + [0] * 11

stream = CudaStream()
tx_pipeline = PdschTxPipelineFactory().create(
    AerialPdschTxConfig(cell_id=cell_id, num_tx_ant=num_tx_ant), stream)
rx_pipeline = PuschRxPipelineFactory().create(AerialPuschRxConfig(
    cell_id=cell_id, num_rx_ant=num_rx_ant, enable_pusch_tdi=1, eq_coeff_algo=1,
    ldpc_kernel_launch=PuschLdpcKernelLaunch.PUSCH_RX_LDPC_STREAM_SEQUENTIAL), stream)

_cfg_cache = {}


def mcs_cfg(mcs):
    """TX (PDSCH used as a PUSCH emulator) and RX configuration for one MCS."""
    if mcs not in _cfg_cache:
        qm, cr = get_mcs(mcs, mcs_table + 1)
        tbs = get_tb_size(mod_order=qm, code_rate=cr, dmrs_syms=dmrs_syms, num_prbs=num_prbs,
                          start_sym=start_sym, num_symbols=num_symbols, num_layers=layers)
        tx_cfg = PdschConfig(
            ue_configs=[PdschUeConfig(
                cw_configs=[PdschCwConfig(mcs_table=mcs_table, mcs_index=mcs,
                                          code_rate=int(cr * 10), mod_order=qm)],
                scid=scid, dmrs_scrm_id=dmrs_scrm_id, layers=layers, dmrs_ports=dmrs_ports,
                rnti=rnti, data_scid=data_scid, precoding_matrix=None)],
            num_dmrs_cdm_grps_no_data=num_dmrs_cdm_grps_no_data, start_prb=start_prb,
            num_prbs=num_prbs, dmrs_syms=dmrs_syms, start_sym=start_sym,
            num_symbols=num_symbols)
        rx_cfg = [PuschConfig(
            ue_configs=[PuschUeConfig(scid=scid, layers=layers, dmrs_ports=dmrs_ports,
                                      rnti=rnti, data_scid=data_scid, mcs_table=mcs_table,
                                      mcs_index=mcs, code_rate=int(cr * 10), mod_order=qm,
                                      tb_size=tbs // 8)],
            num_dmrs_cdm_grps_no_data=num_dmrs_cdm_grps_no_data, dmrs_scrm_id=dmrs_scrm_id,
            start_prb=start_prb, num_prbs=num_prbs, dmrs_syms=dmrs_syms, dmrs_max_len=1,
            dmrs_add_ln_pos=0, start_sym=start_sym, num_symbols=num_symbols)]
        _cfg_cache[mcs] = (qm, cr, tbs, tx_cfg, rx_cfg)
    return _cfg_cache[mcs]


def run_slot(mcs, slot_idx, channel_fn):
    """Send one TB, pass it through the channel, decode. Return True if the TB is correct."""
    qm, cr, _, tx_cfg, rx_cfg = mcs_cfg(mcs)
    slot = slot_idx % num_slots_per_frame
    tb_np = random_tb(mod_order=qm, code_rate=cr, dmrs_syms=dmrs_syms, num_prbs=num_prbs,
                      start_sym=start_sym, num_symbols=num_symbols, num_layers=layers)
    tx = tx_pipeline(slot=slot, tb_inputs=[cp.array(tb_np, dtype=cp.uint8, order="F")],
                     config=[tx_cfg])
    rx = channel_fn(tx, slot_idx)
    _, tbs = rx_pipeline(slot=slot, rx_slot=rx, config=rx_cfg)
    return np.array_equal(tbs[0], tb_np)


ES = None  # mean energy per occupied RE from the transmitter (measured once)


def freq_channel(tx, h, snr_db):
    """y[k, s, r] = sqrt(snr) * h[k, r] * x[k, s] / sqrt(Es) + CN(0, 1)."""
    global ES
    x = tx[:, :, 0]
    if ES is None:
        p = cp.abs(x) ** 2
        ES = float(p[p > 0].mean())
        print(f"[info] tx {tx.shape} {tx.dtype}, Es per occupied RE = {ES:.3f}")
    g = np.sqrt(10 ** (snr_db / 10) / ES)
    y = g * h[:, None, :] * x[:, :, None]
    noise = (rng.standard_normal(y.shape, dtype=cp.float32)
             + 1j * rng.standard_normal(y.shape, dtype=cp.float32)) / np.sqrt(2)
    return (y + noise).astype(tx.dtype)


def make_tdl(ds_ns):
    ch = FadingChannel(
        channel_config=TdlChannelConfig(delay_profile="A", delay_spread=float(ds_ns),
                                        max_doppler_shift=0.8333 * fc / 3e8,
                                        n_bs_ant=num_rx_ant, n_ue_ant=num_tx_ant),
        n_sc=fft_size - sum(guard), numerology=1, n_fft=fft_size,
        n_symbol_slot=num_ofdm_symbols, cuda_stream=stream)

    def fn(tx, slot_idx, snr_db):
        ch.reset()
        y = ch(freq_in=tx.transpose((2, 1, 0))[None, None, ...], tti_idx=slot_idx,
               snr_db=snr_db, enable_swap_tx_rx=True)
        return y[0, 0].transpose((2, 1, 0))
    return fn


ds_med = float(np.nanmedian(rt["ds_ns"]))
ones = cp.ones((H_norm.shape[1], num_rx_ant), cp.complex64)
channels = {
    "AWGN": lambda tx, s, snr: freq_channel(tx, ones, snr),
    "TDL-A 30 ns": make_tdl(30.0),
    f"TDL-A {ds_med:.0f} ns": make_tdl(ds_med),
    "Sionna RT maritime": lambda tx, s, snr: freq_channel(tx, H_norm_gpu[s % n_pts], snr),
}

# ============ A. BLER vs Es/N0 (MCS 2) =======================================
MCS_A, MAX_SLOTS, MIN_ERR = 2, 304, 50       # 304 = 2 passes over the 152-point route
esno = np.arange(-8.0, 10.01, 1.0)
bler_a = {k: np.full(len(esno), np.nan) for k in channels}
t0 = time.time()
print(f"\nA. BLER PUSCH MCS {MCS_A}, 273 PRB, 1T2R, fc {fc / 1e9:.2f} GHz")
print(f"{'Es/N0':>6} " + " ".join(f"{k:>18}" for k in channels))
done = {k: 0 for k in channels}            # count consecutive BLER=0 points
for i, snr in enumerate(esno):
    for name, ch in channels.items():
        if done[name] >= 2:
            continue
        err = 0
        for s in range(MAX_SLOTS):
            err += not run_slot(MCS_A, s, lambda tx, si: ch(tx, si, snr))
            if err >= MIN_ERR:
                break
        bler_a[name][i] = err / (s + 1)
        done[name] = done[name] + 1 if err == 0 else 0
    print(f"{snr:>6.1f} " + " ".join(f"{bler_a[k][i]:>18.3f}" for k in channels))
print(f"A done: {time.time() - t0:.1f} s")

# ============ B. Link budget & adaptive MCS along the route ==================
P_UE_DBM, G_BS_DBI, NF_DB = 23.0, 0.0, 5.0   # isotropic antenna, same as the ray tracer
n_re = num_prbs * 12
p_re = P_UE_DBM - 10 * np.log10(n_re)
n_re_dbm = -174 + 10 * np.log10(30e3) + NF_DB
snr_raw = p_re + rt["gain_db"] + G_BS_DBI - n_re_dbm
# Path power with excess delay > CP is not captured by the frequency-domain model;
# treat it as interference (ISI): SINR = (1-f) S / (N + f S).
f_cp = rt["p_beyond_cp"]
s_lin = 10 ** (snr_raw / 10)
snr_pt = 10 * np.log10((1 - f_cp) * s_lin / (1 + f_cp * s_lin))
MCS_LIST = [27, 24, 21, 18, 15, 12, 9, 6, 3, 0]
SLOTS_B, MAX_ERR_B = 20, 2                    # BLER <= 10%
best_mcs = np.full(n_pts, -1)
best_bler = np.full(n_pts, np.nan)
rate_mbps = np.zeros(n_pts)
t0 = time.time()
print(f"\nB. Link budget: UE {P_UE_DBM} dBm / {num_prbs} PRB, NF {NF_DB} dB, "
      f"BS antenna {G_BS_DBI} dBi -> SNR per RE median {np.median(snr_pt):.1f} dB "
      f"[{snr_pt.min():.1f} .. {snr_pt.max():.1f}] (SNR without ISI median {np.median(snr_raw):.1f} dB)")
for p in range(n_pts):
    h = H_norm_gpu[p]
    for mcs in MCS_LIST:
        err = 0
        for s in range(SLOTS_B):
            err += not run_slot(mcs, s, lambda tx, si: freq_channel(tx, h, snr_pt[p]))
            if err > MAX_ERR_B:
                break
        if err <= MAX_ERR_B:
            best_mcs[p], best_bler[p] = mcs, err / SLOTS_B
            rate_mbps[p] = mcs_cfg(mcs)[2] * (1 - err / SLOTS_B) / slot_s / 1e6
            break
    if p % 25 == 0:
        print(f"  point {p:3d}: SNR {snr_pt[p]:5.1f} dB, DS {rt['ds_ns'][p]:5.0f} ns -> "
              f"MCS {best_mcs[p]}, {rate_mbps[p]:.0f} Mbps")
print(f"B done: {time.time() - t0:.1f} s")
print(f"MCS median {np.median(best_mcs):.0f} [{best_mcs.min()}..{best_mcs.max()}], "
      f"UL PHY rate median {np.median(rate_mbps):.0f} Mbps [{rate_mbps.min():.0f}.."
      f"{rate_mbps.max():.0f}] (if every slot were UL; TDD reduces this)")

free, total = cp.cuda.runtime.memGetInfo()
print(f"free VRAM: {free / 1e9:.2f} / {total / 1e9:.2f} GB")
np.savez(out, esno=esno, names=np.array(list(channels)),
         bler_a=np.array([bler_a[k] for k in channels]), mcs_a=MCS_A,
         snr_pt=snr_pt, snr_raw=snr_raw, p_beyond_cp=f_cp, best_mcs=best_mcs, best_bler=best_bler, rate_mbps=rate_mbps,
         ue_xy=rt["ue_xy"], bs_pos=rt["bs_pos"], ds_ns=rt["ds_ns"], gain_db=rt["gain_db"],
         p_ue_dbm=P_UE_DBM, nf_db=NF_DB, g_bs_dbi=G_BS_DBI)
print(f"-> {out}")
