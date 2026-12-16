#!/usr/bin/env bash
# Install Docker Engine + NVIDIA Container Toolkit + git-lfs on Ubuntu 24.04
# (run on the GPU host), the prerequisites for the Aerial CUDA-Accelerated RAN container.
# Run as a regular user; sudo will ask for your password once.
set -euo pipefail

echo "== Base packages"
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg git-lfs

echo "== Official Docker repository"
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME:-$VERSION_CODENAME} stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null

echo "== NVIDIA Container Toolkit repository"
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

echo "== Install"
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin nvidia-container-toolkit

echo "== Configure the NVIDIA runtime for Docker"
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

echo "== Allow $USER to use docker without sudo"
sudo usermod -aG docker "$USER"

git lfs install --skip-repo

echo "== GPU test inside a container"
sudo docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L

echo "DONE. The docker group takes effect at your next (SSH) login."
