"""Limit the cuPHY PUSCH pipeline capacity so it fits in ~1.5 GB of VRAM.

The cuPHY defaults (nMax* = 0) allocate for a multi-UE production load and run
out of memory on an 8 GB GPU that is shared with other workloads. These
simulations use 1 UE / 1 TB only.
Import this module BEFORE creating any PUSCH pipeline.

Usage: copy this file next to the script that imports it, inside the Aerial
container's pyaerial/notebooks folder (where the pyAerial scripts are run).
"""
import importlib

import aerial.pycuphy.util as _pyutil

_orig_get_pusch_stat_prms = _pyutil.get_pusch_stat_prms
SMALL_CAPS = dict(nMaxTbs=1, nMaxCbsPerTb=32, nMaxTotCbs=32, nMaxRx=2, nMaxPrb=273,
                  nMaxTbPerNode=1, nMaxLdpcHetConfigs=4)


def _small_pusch_stat_prms(*args, **kwargs):
    prms = _orig_get_pusch_stat_prms(*args, **kwargs)
    return prms._replace(**{k: type(getattr(prms, k))(v) for k, v in SMALL_CAPS.items()})


for _mod in ["aerial.phy5g.pusch.pusch_rx", "aerial.phy5g.algorithms.cfo_ta_estimator",
             "aerial.phy5g.algorithms.channel_equalizer",
             "aerial.phy5g.algorithms.noise_intf_estimator",
             "aerial.phy5g.algorithms.channel_estimator",
             "aerial.phy5g.algorithms.rsrp_estimator"]:
    _m = importlib.import_module(_mod)
    if hasattr(_m, "get_pusch_stat_prms"):
        _m.get_pusch_stat_prms = _small_pusch_stat_prms
