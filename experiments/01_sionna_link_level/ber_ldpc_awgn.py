"""Sionna 2.x smoke test: BER/BLER of 5G NR LDPC + 16-QAM over an AWGN channel.

Run on a GPU machine, inside your Sionna virtual environment:
    python ber_ldpc_awgn.py
The batch is kept small so it fits in ~1 GB of free VRAM when the GPU is
shared with other workloads.
"""
import time

import numpy as np
import torch

from sionna.phy.channel import AWGN
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Constellation, Demapper, Mapper
from sionna.phy.utils import ebnodb2no

# Sionna 2.x only accepts a full device name ("cuda:0"), not "cuda".
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
K, N = 512, 1024           # info bits, codeword bits (rate 1/2)
BITS_PER_SYMBOL = 4        # 16-QAM
BATCH = 2000

source = BinarySource(device=DEVICE)
encoder = LDPC5GEncoder(K, N, device=DEVICE)
decoder = LDPC5GDecoder(encoder, hard_out=True, device=DEVICE)
constellation = Constellation("qam", BITS_PER_SYMBOL, device=DEVICE)
mapper = Mapper(constellation=constellation, device=DEVICE)
demapper = Demapper("app", constellation=constellation, device=DEVICE)
channel = AWGN(device=DEVICE)

print(f"device={DEVICE}  LDPC({N},{K}) 16-QAM  batch={BATCH}")
print(f"{'Eb/N0 [dB]':>10} {'BER':>12} {'BLER':>10}")
t0 = time.time()
with torch.no_grad():
    for ebno_db in np.arange(0.0, 6.5, 1.0):
        no = ebnodb2no(float(ebno_db), BITS_PER_SYMBOL, K / N)
        b = source([BATCH, K])
        x = mapper(encoder(b))
        y = channel(x, no)
        b_hat = decoder(demapper(y, no))
        err = (b != b_hat).float()
        ber = err.mean().item()
        bler = (err.sum(dim=1) > 0).float().mean().item()
        print(f"{ebno_db:>10.1f} {ber:>12.3e} {bler:>10.3f}")
print(f"finished in {time.time() - t0:.1f} s")
if DEVICE.startswith("cuda"):
    print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
