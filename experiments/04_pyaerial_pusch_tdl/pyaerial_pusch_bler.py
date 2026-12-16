"""pyAerial smoke test: PUSCH link-level BLER over a TDL-A fading channel (3GPP TR 38.901).

Adapted from pyaerial/notebooks/example_pusch_simulation.ipynb (Aerial 26-2),
with fewer slots so it runs fast and uses little VRAM (the GPU can stay shared
with other workloads).
Requires aerial_small_caps.py (from experiments/common) to be copied next to this
script, inside the Aerial container's pyaerial/notebooks folder.
Run inside the Aerial container, with the pyAerial venv active:
    python3 pyaerial_pusch_bler.py
"""
import os
import time
from collections import defaultdict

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
from aerial.phy5g.pusch import (  # noqa: E402
    PuschRxPipelineFactory, SeparablePuschRxPipelineFactory,
)
from aerial.pycuphy.types import PuschLdpcKernelLaunch  # noqa: E402
from aerial.util.cuda import CudaStream  # noqa: E402

# --- Simulation parameters (scaled down from the notebook) -------------------
esno_db_range = np.arange(-7.5, 2.5, 1.0)
max_slots = 400          # notebook: 10000
min_tb_errors = 50       # notebook: 250

num_ofdm_symbols, fft_size, guard = 14, 4096, (410, 410)
num_slots_per_frame = 20
num_tx_ant, num_rx_ant, cell_id = 1, 2, 41
rnti, scid, data_scid, layers = 1234, 0, 0, 1
mcs_index, mcs_table, dmrs_ports = 2, 0, 1
start_prb, num_prbs, start_sym, num_symbols = 0, 273, 2, 12
dmrs_scrm_id = 41
dmrs_syms = [0, 0, 1] + [0] * 11
num_dmrs_cdm_grps_no_data = 2
mod_order, code_rate = get_mcs(mcs_index, mcs_table + 1)
tb_size = get_tb_size(mod_order=mod_order, code_rate=code_rate, dmrs_syms=dmrs_syms,
                      num_prbs=num_prbs, start_sym=start_sym, num_symbols=num_symbols,
                      num_layers=layers)
carrier_frequency, speed = 3.5e9, 0.8333

stream = CudaStream()

# --- TX: the PDSCH pipeline is used to emulate the PUSCH transmission -------
pdsch_config = PdschConfig(
    ue_configs=[PdschUeConfig(
        cw_configs=[PdschCwConfig(mcs_table=mcs_table, mcs_index=mcs_index,
                                  code_rate=int(code_rate * 10), mod_order=mod_order)],
        scid=scid, dmrs_scrm_id=dmrs_scrm_id, layers=layers, dmrs_ports=dmrs_ports,
        rnti=rnti, data_scid=data_scid, precoding_matrix=None)],
    num_dmrs_cdm_grps_no_data=num_dmrs_cdm_grps_no_data, start_prb=start_prb,
    num_prbs=num_prbs, dmrs_syms=dmrs_syms, start_sym=start_sym, num_symbols=num_symbols)
tx_pipeline = PdschTxPipelineFactory().create(
    AerialPdschTxConfig(cell_id=cell_id, num_tx_ant=num_tx_ant), stream)

# --- RX: two variants of the cuPHY PUSCH receiver ---------------------------
pusch_configs = [PuschConfig(
    ue_configs=[PuschUeConfig(scid=scid, layers=layers, dmrs_ports=dmrs_ports, rnti=rnti,
                              data_scid=data_scid, mcs_table=mcs_table, mcs_index=mcs_index,
                              code_rate=int(code_rate * 10), mod_order=mod_order,
                              tb_size=tb_size // 8)],
    num_dmrs_cdm_grps_no_data=num_dmrs_cdm_grps_no_data, dmrs_scrm_id=dmrs_scrm_id,
    start_prb=start_prb, num_prbs=num_prbs, dmrs_syms=dmrs_syms, dmrs_max_len=1,
    dmrs_add_ln_pos=0, start_sym=start_sym, num_symbols=num_symbols)]
rx_config = AerialPuschRxConfig(
    cell_id=cell_id, num_rx_ant=num_rx_ant, enable_pusch_tdi=1, eq_coeff_algo=1,
    ldpc_kernel_launch=PuschLdpcKernelLaunch.PUSCH_RX_LDPC_STREAM_SEQUENTIAL)
pipelines = {"Fused": PuschRxPipelineFactory().create(rx_config, stream)}
try:  # Separable needs extra VRAM (its equalizer allocates its own); skip on OOM
    pipelines["Separable"] = SeparablePuschRxPipelineFactory().create(rx_config, stream)
except RuntimeError as e:
    print(f"[info] Separable receiver skipped: {e}")

# --- TDL-A channel, 30 ns, 3.5 GHz ------------------------------------------
channel = FadingChannel(
    channel_config=TdlChannelConfig(delay_profile="A", delay_spread=30.0,
                                    max_doppler_shift=speed * carrier_frequency / 3e8,
                                    n_bs_ant=num_rx_ant, n_ue_ant=num_tx_ant),
    n_sc=fft_size - sum(guard), numerology=1, n_fft=fft_size,
    n_symbol_slot=num_ofdm_symbols, cuda_stream=stream)


def apply_channel(tx, snr_db, slot_idx):
    x = tx.transpose((2, 1, 0))[None, None, ...]
    y = channel(freq_in=x, tti_idx=slot_idx, snr_db=snr_db, enable_swap_tx_rx=True)
    return y[0, 0].transpose((2, 1, 0))


print(f"PUSCH {num_prbs} PRB, MCS {mcs_index} (Qm={mod_order}, R={code_rate / 1024:.3f}), "
      f"TB {tb_size} bit, 1T{num_rx_ant}R, TDL-A 30 ns, 3.5 GHz")
print(f"{'Es/N0 dB':>8} {'slots':>6} " + " ".join(f"{'BLER ' + n:>15}" for n in pipelines))
exec_times, total_slots = defaultdict(float), 0
t_start = time.time()
for esno_db in esno_db_range:
    errors = defaultdict(int)
    for slot_idx in range(max_slots):
        channel.reset()
        slot_number = slot_idx % num_slots_per_frame
        tb_np = random_tb(mod_order=mod_order, code_rate=code_rate, dmrs_syms=dmrs_syms,
                          num_prbs=num_prbs, start_sym=start_sym, num_symbols=num_symbols,
                          num_layers=layers)
        tb = cp.array(tb_np, dtype=cp.uint8, order="F")
        tx = tx_pipeline(slot=slot_number, tb_inputs=[tb], config=[pdsch_config])
        rx = apply_channel(tx, esno_db, slot_idx)
        for name, pipe in pipelines.items():
            t0 = time.time()
            _, tbs = pipe(slot=slot_number, rx_slot=rx, config=pusch_configs)
            exec_times[name] += time.time() - t0
            errors[name] += int(not np.array_equal(tbs[0], tb_np))
        if min(errors.values()) >= min_tb_errors:
            break
    n = slot_idx + 1
    total_slots += n
    print(f"{esno_db:>8.1f} {n:>6} " + " ".join(f"{errors[k] / n:>15.3f}" for k in pipelines))

print(f"total {time.time() - t_start:.1f} s for {total_slots} slots")
for name, t in exec_times.items():
    print(f"mean {name} receiver time: {t / total_slots * 1000:.2f} ms/slot")
free, total = cp.cuda.runtime.memGetInfo()
print(f"free VRAM at the end: {free / 1e9:.2f} / {total / 1e9:.2f} GB")
