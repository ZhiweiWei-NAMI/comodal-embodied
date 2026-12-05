#!/usr/bin/env bash
set -euo pipefail

# Persistent launcher for Colab >= A100 40GB GPU + Google Drive daemon
source "$HOME/.config/proxy/env.sh"
proxy_on

export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"
export PYTHONUNBUFFERED="1"
LOG_DIR="/mnt/nas/zhiweiw/scratch/logs/colab_daemon"
mkdir -p "${LOG_DIR}"

exec /mnt/nas/zhiweiw/envs/conda/colab_py312/bin/python \
  /home/zhiweiw/nas/projects/embodied_sim/u_physreuse/colab/colab_a100_daemon.py
