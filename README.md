# NVIDIA 6G Developer Program - Marine

## 1. Project Overview

This project is part of our research at the FSSD Connectivity Lab following our acceptance into
the [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program).

The objective is to understand what 5G and future 6G links actually experience at sea: how
electromagnetic waves propagate over water, why vessels in busy coastal waters lose service where
coverage maps say they should have it, and how AI-native radio access networks could make
maritime links more reliable.

The project begins with the radio physics of the sea, modelled in Python. It then brings up NVIDIA's
GPU-accelerated 6G stack on modest lab hardware: Sionna, Sionna RT, Aerial cuPHY and pyAerial. The
last step connects the tools. Channels ray-traced along a real vessel route are fed into the GPU 5G NR
receiver, and that produced the first real finding of this repository (see
[Experiment 05](#experiment-05--ray-traced-maritime-channels-in-a-5g-nr-uplink-receiver)). The
work continues toward learned channel estimation and a digital twin of a coastal area with NVIDIA
Aerial Omniverse Digital Twin.

Lab notebook with longer write-ups: **[FSSD Connectivity Lab](https://rediramli.web.id/labresearch/)**

![Ray-traced maritime channels into the cuPHY PUSCH receiver](images/05_maritime_rt_pusch.webp)

---

## Contents

1. [Project Overview](#1-project-overview)
2. [Research objectives](#2-research-objectives)
3. [Hardware and software](#3-hardware-and-software)
4. [Radio physics over the sea](#4-radio-physics-over-the-sea)
5. [Experiments](#5-experiments)
6. [Key findings](#6-key-findings)
7. [Limitations](#7-limitations)
8. [Roadmap](#8-roadmap)
9. [Reproducing the experiments](#9-reproducing-the-experiments)
10. [Resources](#10-resources)
11. [Author](#11-author)

---

## 2. Research objectives

- Understand the propagation physics that make the sea different from land: sea-surface
  reflection, earth curvature and long coastline echoes.
- Bring up the NVIDIA 6G research stack (Sionna, Sionna RT, Aerial cuPHY, pyAerial) on a small-lab
  GPU and document what it takes.
- Replace textbook channel models with **ray-traced maritime channels** along measured vessel
  routes, and evaluate a real 5G NR receiver over them.
- Identify where standard receivers break at sea, as a starting point for **AI-native RAN**
  techniques (for example learned channel estimation).
- Work towards a **digital twin for maritime connectivity**: measurements, ray tracing and
  link-level simulation in one loop.

## 3. Hardware and software

The setup is deliberately modest. Everything below runs on **one 8 GB laptop GPU** that is also
serving a TelecomGPT language model (about 6.6 GB). Every experiment therefore fits in roughly
**1.5 GB of VRAM**.

| Component | Details |
|---|---|
| GPU | NVIDIA RTX PRO 2000 Blackwell (laptop), 8 GB, compute capability 12.0 |
| CPU / RAM | Intel Core Ultra 9 285H, 62 GB |
| OS / driver | Ubuntu 24.04, NVIDIA driver 595 (CUDA 13.2) |
| Edge node (not yet used) | Jetson Orin NX 16 GB, JetPack 5.1.3 |
| Containers | Docker 29 + NVIDIA Container Toolkit 1.20 ([setup script](setup/install_docker_nvidia.sh)) |
| Sionna | 2.2.1 (PyTorch-based), Sionna RT on Mitsuba `cuda_ad_mono_polarized` (OptiX) |
| Aerial | Aerial CUDA-Accelerated RAN 26-2 container (CUDA 13.3), cuPHY built for `sm_120` |
| pyAerial | Built from the same release (`pyaerial-x86` preset) |

## 4. Radio physics over the sea

Script: [`experiments/00_marine_fundamentals/marine_fundamentals.py`](experiments/00_marine_fundamentals/marine_fundamentals.py)
(NumPy + Matplotlib only, no GPU needed). Its printed output is in
[`output.txt`](experiments/00_marine_fundamentals/output.txt).

### 4.1 Wavelength and free-space path loss

$$
\lambda=\frac{c}{f},\qquad FSPL=20\log_{10}\left(\frac{4\pi d f}{c}\right)
$$

| Band | Wavelength | FSPL at 1 km | FSPL at 10 km |
|---|---:|---:|---:|
| 700 MHz | 42.8 cm | 89.4 dB | 109.4 dB |
| 1.8 GHz | 16.7 cm | 97.6 dB | 117.6 dB |
| 2.65 GHz | 11.3 cm | 100.9 dB | 120.9 dB |
| 3.5 GHz | 8.6 cm | 103.3 dB | 123.3 dB |
| 28 GHz | 1.1 cm | 121.4 dB | 141.4 dB |

At sea, distances are long and there is little to block the signal, so low bands carry most of
the coverage. Mid-band capacity (2.6 / 3.5 GHz) is available closer to shore.

![FSPL for maritime bands](images/f1_fspl_maritime_bands.png)

### 4.2 The sea is a mirror: two-ray propagation

Over open water, the receiver sees the direct path plus a strong reflection from the sea surface.
The two paths add with a phase difference:

$$
E \propto \frac{e^{-jkr_{d}}}{r_{d}} + \Gamma(\psi)\,\frac{e^{-jkr_{r}}}{r_{r}},\qquad
r_{d}=\sqrt{d^2+(h_1-h_2)^2},\quad r_{r}=\sqrt{d^2+(h_1+h_2)^2}
$$

$\Gamma(\psi)$ is the Fresnel reflection coefficient of sea water at grazing angle $\psi$, with
complex permittivity $\varepsilon_c=\varepsilon_r - j\sigma/(\omega\varepsilon_0)$.
The values used here are $\varepsilon_r=70$ and $\sigma=5$ S/m, the same as in the ray-tracing
scene. At 2.65 GHz this gives $\varepsilon_c \approx 70 - j33.9$.

Close to the site the two paths interfere and produce deep fades. Beyond the breakpoint

$$
d_{b}=\frac{4h_1h_2}{\lambda}
$$

the received power falls at 40 dB per decade instead of 20. For a 35 m site and a 3 m vessel
antenna at 2.65 GHz, $d_b \approx 3.7$ km. The two-ray path gain at 1 km is −102 dB, which matches
the −100 to −109 dB that Sionna RT finds along the route in Experiment 05.

![Two-ray model over sea](images/f2_two_ray_sea.png)

### 4.3 Radio horizon

The earth's curvature, with standard refraction (an effective radius of 4/3 of the earth's), limits
line of sight:

$$
d_{horizon}\,[\text{km}] \approx 4.12\left(\sqrt{h_1\,[\text{m}]}+\sqrt{h_2\,[\text{m}]}\right)
$$

| Site height | Vessel antenna | Radio horizon |
|---:|---:|---:|
| 35 m | 3 m | 31.5 km |
| 35 m | 10 m | 37.4 km |
| 100 m | 3 m | 48.3 km |

![Radio horizon](images/f3_radio_horizon.png)

### 4.4 Long echoes and the OFDM cyclic prefix

An echo that travels $\Delta d$ further than the direct path arrives $\Delta t = \Delta d / c$
later. OFDM absorbs echoes that fall inside the cyclic prefix (CP). The normal CP is about 7% of
the symbol length:

| Subcarrier spacing | Cyclic prefix | Extra path covered |
|---:|---:|---:|
| 15 kHz | 4.69 µs | 1,405 m |
| 30 kHz | 2.34 µs | 703 m |
| 60 kHz | 1.17 µs | 351 m |

On land, echoes kilometres long are rare. At sea, a coastline or a breakwater 1.5 km behind the
vessel creates an echo with roughly 3 km of extra path, which arrives **10 µs** late. That is far
outside the CP at any mid-band numerology. Experiment 05 shows what this does to a real receiver.

![Echo delay vs cyclic prefix](images/f4_echo_vs_cyclic_prefix.png)

### 4.5 Uplink link budget

$$
N=kTB,\qquad SNR_{RE} = \underbrace{P_{UE}-10\log_{10}N_{RE}}_{\text{power per resource element}} + G_{path} - \underbrace{(-174+10\log_{10}\Delta f + NF)}_{\text{noise per resource element}}
$$

| Quantity | Value |
|---|---:|
| Thermal noise, 100 MHz at 290 K | −94.0 dBm |
| UE power per resource element (23 dBm over 273 PRB × 12) | −12.2 dBm |
| Noise per resource element (30 kHz, NF 5 dB) | −124.2 dBm |
| SNR per RE | 112.1 dB + path gain |

With a path gain of −103 dB this gives an SNR of 9.1 dB. The Shannon bound $C=B\log_2(1+SNR)$ over
100 MHz is then about 318 Mbps.

## 5. Experiments

| # | Experiment | Tool | Folder |
|---|---|---|---|
| 00 | Radio physics over the sea | NumPy | [`00_marine_fundamentals`](experiments/00_marine_fundamentals) |
| 01 | 5G NR LDPC link-level BLER | Sionna 2.2 | [`01_sionna_link_level`](experiments/01_sionna_link_level) |
| 02 | GPU ray tracing smoke test | Sionna RT | [`02_sionna_rt_munich`](experiments/02_sionna_rt_munich) |
| 03 | LDPC decoder throughput | Aerial cuPHY | [`03_aerial_cuphy_ldpc`](experiments/03_aerial_cuphy_ldpc) |
| 04 | Full PUSCH receiver, 3GPP TDL-A | pyAerial | [`04_pyaerial_pusch_tdl`](experiments/04_pyaerial_pusch_tdl) |
| 05 | Ray-traced maritime channels → PUSCH receiver | Sionna RT + pyAerial | [`05_maritime_rt_to_pyaerial`](experiments/05_maritime_rt_to_pyaerial) |

### Experiment 01 — 5G NR LDPC link-level BLER

Rate-1/2 5G NR LDPC (k = 512, n = 1024) with 16-QAM over AWGN, run on the GPU.

| Eb/N0 (dB) | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| BLER | 1.000 | 1.000 | 1.000 | 0.740 | 0.039 | 0 | 0 |

The full curve took 4.5 s, with 677 MB peak VRAM.
Gotcha: Sionna 2.x needs the device as `"cuda:0"`; plain `"cuda"` fails with *Invalid device*.

### Experiment 02 — GPU ray tracing smoke test (Sionna RT)

Built-in Munich scene at 3.5 GHz, with one rooftop transmitter and one street receiver.

- 26 paths, total path gain −71.8 dB.
- The line-of-sight delay is **273.9 ns**, against 273.7 ns from geometry.
  (`paths.cir()` normalises delays by default; pass `normalize_delays=False` for absolute delays.)
- A 603 × 738-cell radio map took **0.39 s on the GPU**, against 0.56 s on the CPU.

![Sionna RT Munich radio map](images/02_sionna_rt_munich.webp)

### Experiment 03 — Aerial cuPHY LDPC decoder

cuPHY's official targets are data-centre GPUs. Here it was built for Blackwell only:

```bash
cmake --preset minimal-x86 -DCMAKE_CUDA_ARCHITECTURES=120-real
cmake --build build-minimal-x86 --target cuphy_ex_ldpc
```

| Modulation | SNR | Decoder throughput | BLER |
|---|---:|---:|---:|
| QPSK | 6.86 dB | 14.89 Gbps | 9.97% |
| 256-QAM | 24.75 dB | 14.87 Gbps | 10.08% |

The throughput is measured inside the cuPHY benchmark; it is not end-to-end network throughput.
On a single-GPU workstation, `AERIAL_CHECK_GDRDRV=0` skips the launcher's check for the GDRCopy
kernel module.

### Experiment 04 — Full 5G NR PUSCH receiver in pyAerial (3GPP TDL-A)

The link is 100 MHz (273 PRB, 30 kHz SCS), MCS 2, 1T2R, over TDL-A with 30 ns delay spread at
3.5 GHz. The receiver is cuPHY's fused PUSCH receiver: channel estimation, equalisation, demapping
and LDPC decoding.

The default pipeline runs out of memory next to the LLM, because cuPHY sizes its buffers for a
production multi-user cell. [`aerial_small_caps.py`](experiments/common/aerial_small_caps.py)
caps those static parameters for a single-user link simulation:

```python
import aerial_small_caps  # noqa: F401  (import before creating PUSCH pipelines)
```

| Es/N0 (dB) | −7.5 | −6.5 | −5.5 | −4.5 | −3.5 | −2.5 | −1.5 | −0.5 | 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| BLER | 0.926 | 0.909 | 0.676 | 0.515 | 0.265 | 0.095 | 0.022 | 0.010 | 0.000 |

This run covered 2,469 slots in 5.7 s, about 0.97 ms per slot for the receiver including Python
overhead. The separable receiver still runs out of memory, because its equaliser allocates
independently.

![Day-one summary](images/day1_summary.webp)

### Experiment 05 — Ray-traced maritime channels in a 5G NR uplink receiver

**Pipeline**

1. **Scene:** a coastal ray-tracing scene (sea surface plus land, 12 × 12 km, 2.65 GHz) built for a
   vessel measurement campaign in the PSA Agility project.
2. **Ray tracing:** Sionna RT on the GPU traces one base-station site (2 antennas, 35 m) to 152
   positions along the measured vessel route (antenna at 3 m), with up to 6 bounces. All 152 points
   take 0.7 s.
3. **Channel:** each impulse response becomes $H[k,\text{ant}]$ on the 3,276 subcarriers of a
   100 MHz carrier (by reciprocity, uplink = downlink transposed). It is applied per resource
   element: $y = Hx + n$.
4. **Receiver:** the cuPHY fused PUSCH receiver through pyAerial, 273 PRB, 1T2R.

**What the ray tracer sees.** All 152 positions are line of sight. The sea reflection gives a
Rician K-factor of only about 3 dB. The median RMS delay spread is **1.3 µs**, 40 times TDL-A's
30 ns. Land echoes reach up to 25 µs of excess delay.

**Result A: an error floor the standard models miss** (MCS 2, each position normalised to unit
power)

| Channel | Es/N0 at 10% BLER | Error floor |
|---|---:|---|
| AWGN | ≈ −5 dB | none |
| 3GPP TDL-A, 30 ns | ≈ −2 dB | none |
| 3GPP TDL-A, 1,298 ns (same delay spread as the route) | ≈ −2 dB | none |
| **Sionna RT, maritime route** | ≈ −3.5 dB | **4.6%, flat up to 10 dB** |

The 4.6% is exactly 7 of the 152 positions, and those 7 fail in every slot even at 10 dB. They form
one contiguous stretch of the route. There a land echo arrives at about **10 µs**, carrying −13 dB
of the received power, outside the 2.34 µs cyclic prefix.

To verify the cause, the channel was rebuilt without the paths beyond the CP. The BLER at all 152
positions then dropped to **zero** ([`diag_floor.py`](experiments/05_maritime_rt_to_pyaerial/diag_floor.py)).
The long echo breaks DMRS-based channel estimation; noise is not the cause.

**Result B: uplink rate along the route.** The link budget used the ray-traced path gain, a 23 dBm
UE, NF 5 dB and an isotropic site antenna, with out-of-CP power counted as interference. The best
MCS with BLER ≤ 10% gave a median uplink PHY rate of **172 Mbps** (maximum 258 Mbps, assuming every
slot is uplink). The same 7 positions get no usable MCS at all.

The coastal scene and the route come from a partner measurement campaign and are **not
distributed** here. The scripts work with any Mitsuba scene and any CSV of positions; see the
docstrings.

## 6. Key findings

- Over the sea, line of sight does **not** mean an easy channel. The sea-surface reflection gives
  deep two-ray fades near the site and a low K-factor (about 3 dB) along the route.
- Coastline echoes can arrive **10–25 µs** late, several times the 2.34 µs cyclic prefix at
  30 kHz SCS.
- One such echo, at −13 dB, was enough to make the cuPHY PUSCH receiver fail at **every SNR** on
  one stretch of a real vessel route. 3GPP TDL-A, even with a matched delay spread, does not show
  this.
- Ray-traced channels from a digital twin expose receiver failure modes that statistical models
  hide. This motivates long-delay-aware and learned channel estimators for maritime RAN.
- The full NVIDIA stack (Sionna, Sionna RT, Aerial cuPHY, pyAerial) runs on an 8 GB laptop GPU next
  to an LLM. Small labs can do AI-native 6G research.

## 7. Limitations

- Channels are applied in the frequency domain and are static within a slot. True inter-symbol
  interference from out-of-CP echoes is not simulated in the time domain, so real performance on
  the failing stretch is likely worse.
- The study uses isotropic antennas, a single site, no Doppler and no sea-state (wave) dynamics.
- The land geometry is simplified, with generic materials.
- The two-ray and radio-horizon models in Section 4 assume a flat, calm sea plus a 4/3-earth
  correction. Ducting and evaporation layers over the sea are not modelled.
- The full over-the-air Aerial L1 needs a fronthaul NIC and a radio unit, which this lab does not
  have.

## 8. Roadmap

- [x] NVIDIA 6G Developer Program membership
- [x] Docker + NVIDIA Container Toolkit on the lab GPU
- [x] Radio physics over the sea (two-ray, horizon, echo vs cyclic prefix)
- [x] Sionna 2.2 link-level simulation
- [x] Sionna RT GPU ray tracing
- [x] Aerial cuPHY built for Blackwell (`sm_120`)
- [x] pyAerial PUSCH receiver within a 1.5 GB VRAM budget
- [x] Ray-traced maritime channels → cuPHY PUSCH receiver
- [ ] Time-domain simulation of out-of-CP echoes (true ISI)
- [ ] Channel estimators with a longer delay window on the failing stretch
- [ ] Learned (AI-RAN) channel estimation trained on ray-traced maritime channels
- [ ] Vessel mobility: Doppler and time-varying channels along the route
- [ ] Sea-state models: rough-surface reflection and wave shadowing
- [ ] Comparison with measured drive-test KPIs on the same route
- [ ] Aerial Omniverse Digital Twin for a coastal area
- [ ] Edge inference on the Jetson Orin NX

## 9. Reproducing the experiments

```bash
# 00: no GPU needed
pip install -r requirements.txt
python experiments/00_marine_fundamentals/marine_fundamentals.py

# 01-02: Sionna 2.x in a Python venv on an NVIDIA GPU
pip install sionna            # pulls sionna-rt and PyTorch
python experiments/01_sionna_link_level/ber_ldpc_awgn.py
python experiments/02_sionna_rt_munich/rt_munich_test.py cuda

# 03-05: Aerial CUDA-Accelerated RAN container (see setup/ and each script's docstring)
bash setup/install_docker_nvidia.sh
```

Each experiment folder has its own script docstring with exact usage. The pyAerial scripts run
inside the Aerial container with the pyAerial virtual environment active. Copy
`experiments/common/aerial_small_caps.py` next to them.

## 10. Resources

- [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program)
- [NVIDIA Sionna](https://github.com/NVlabs/sionna) and [Sionna RT](https://nvlabs.github.io/sionna/rt/)
- [NVIDIA Aerial CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
- [NVIDIA Aerial Omniverse Digital Twin](https://github.com/NVIDIA/aerial-omniverse-digital-twin)
- 3GPP TR 38.901: channel models for 0.5–100 GHz (TDL profiles)
- 3GPP TS 38.211: NR physical channels and modulation (numerology, cyclic prefix)
- ITU-R P.527: electrical characteristics of the surface of the earth (sea water)

## 11. Author

**Redi Ramli**, FSSD Connectivity Lab

- NVIDIA 6G Developer Program member
- Research on 6G systems, AI-native RAN and marine connectivity
- Lab notebook: [rediramli.web.id/labresearch](https://rediramli.web.id/labresearch/)

---

Started: December 2026
