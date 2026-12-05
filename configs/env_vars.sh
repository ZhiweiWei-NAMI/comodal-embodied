#!/usr/bin/env bash
# Central environment & cache redirection config for embodied_sim on bld
export NAS_ROOT="/mnt/nas/zhiweiw"
export PROJECT_ROOT="${NAS_ROOT}/projects/embodied_sim"
export ISAACSIM_PATH="${NAS_ROOT}/envs/isaac_sim_4.5.0"
export ISAACLAB_PATH="${NAS_ROOT}/envs/isaac_lab_2.1.0"
export TIENKUNG_LAB_PATH="${NAS_ROOT}/envs/tienkung_lab"
export READONLY_MODELS_DIR="/readonly_models"

RAW_ENV_JOB_ID="${JOB_ID:-default}"
export JOB_ID="${RAW_ENV_JOB_ID//[^A-Za-z0-9_-]/_}"
[ -n "${JOB_ID}" ] || export JOB_ID="default"
export HOT_CACHE_ROOT="/tmp/zhiweiw_ov_cache/${JOB_ID}"
mkdir -p "${HOT_CACHE_ROOT}/xdg" "${HOT_CACHE_ROOT}/ov_cache" "${HOT_CACHE_ROOT}/ov_data" "${HOT_CACHE_ROOT}/ov_logs" "${HOT_CACHE_ROOT}/nv_compute"

# Redirect high-churn shader/Kit caches to job-private /tmp (guarded <= 8 GB total)
export XDG_CACHE_HOME="${HOT_CACHE_ROOT}/xdg"
export XDG_DATA_HOME="${HOT_CACHE_ROOT}/ov_data"
export OMNI_CACHE_DIR="${HOT_CACHE_ROOT}/ov_cache"
export OMNI_USER_DATA_DIR="${HOT_CACHE_ROOT}/ov_data"
export OMNI_LOG_DIR="${HOT_CACHE_ROOT}/ov_logs"
export CUDA_CACHE_PATH="${HOT_CACHE_ROOT}/nv_compute"

# Redirect package & HF caches to 2.3TB NAS
export PIP_CACHE_DIR="${NAS_ROOT}/scratch/pip_cache"
export CONDA_PKGS_DIRS="${NAS_ROOT}/scratch/conda_pkgs"
export HF_HOME="${NAS_ROOT}/scratch/hf_cache"

# Vulkan / Omniverse headless flags
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
export OMNI_KIT_ACCEPT_EULA="YES"
export ACCEPT_EULA="Y"
export PRIVACY_CONSENT="Y"
export PYTHONUNBUFFERED="1"
export PYTHONDONTWRITEBYTECODE="1"

# Expose OpenUSD pxr shared libraries & Python bindings inside Isaac Sim container for CPU-only USD tools
for _usd_ext in "${ISAACSIM_PATH}"/extscache/omni.usd.libs-*; do
  if [ -d "${_usd_ext}/bin" ]; then
    export LD_LIBRARY_PATH="${_usd_ext}/bin:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="${_usd_ext}:${PYTHONPATH:-}"
  fi
done
