#!/usr/bin/env bash
# Run the cuPHY LDPC decoder test (Aerial 26-2) on a remote GPU host over SSH.
# Assumes cuPHY is already built in build-minimal-x86 (preset minimal-x86,
# CMAKE_CUDA_ARCHITECTURES=120-real, i.e. a Blackwell GPU such as the RTX PRO 2000).
# Usage (from your workstation):
#   GPU_HOST=user@host [AERIAL_DIR=~/aerial-cuda-accelerated-ran] bash run_cuphy_ldpc.sh
# AERIAL_DIR is the path of the aerial-cuda-accelerated-ran checkout on the GPU host.
set -euo pipefail
GPU_HOST=${GPU_HOST:?set GPU_HOST=user@host}
AERIAL_DIR=${AERIAL_DIR:-'~/aerial-cuda-accelerated-ran'}  # '~' expands on the GPU host
ssh "$GPU_HOST" "cd $AERIAL_DIR && "'\
  B=/opt/nvidia/cuBB/build-minimal-x86/cuPHY/examples/error_correction/cuphy_ex_ldpc; \
  AERIAL_CHECK_GDRDRV=0 ./cuPHY-CP/container/run_aerial.sh \
  "$B -n 10 -Z 384 -w 2888 -p 4 -g 1 -r 10 -P -S 6.8615 -f fp16 -b; \
   $B -n 10 -Z 384 -w 2888 -p 4 -g 1 -r 10 -M QAM256 -S 24.745 -P -f fp16 -b"' \
  2>&1 | grep -E "GPU:|Modulation|throughput|BLER"
