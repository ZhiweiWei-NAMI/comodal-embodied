#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

# Unified safe launcher for the thin Isaac Lab Ubuntu 20.04 container on bld
IMAGE_NAME="${IMAGE_NAME:-zhiweiw/embodied-sim-u20:v1}"
RAW_JOB_ID="${JOB_ID:-interactive_$(date +%Y%m%d_%H%M%S)}"
JOB_ID="${RAW_JOB_ID//[^A-Za-z0-9_-]/_}"
if [ -z "${JOB_ID}" ]; then
  JOB_ID="isaac_job"
fi
GPU_ID="${GPU_ID:-auto}"
MIN_ROOT_FREE_GB=25
MAX_DOCKER_DELTA_GB=8
MAX_HOT_CACHE_GB=8
MAX_HOT_CACHE_MIB=$((MAX_HOT_CACHE_GB * 1024))
# Policy floors: >= 4096 MiB pre-launch free VRAM, >= 1024 MiB runtime reserve (reject lower overrides)
HARD_FLOOR_FREE_VRAM_MIB=4096
HARD_FLOOR_RESERVE_VRAM_MIB=1024
MIN_FREE_VRAM_MIB="${MIN_FREE_VRAM_MIB:-4096}"
MIN_RUNTIME_RESERVE_MIB="${MIN_RUNTIME_RESERVE_MIB:-1024}"
SKIP_VRAM_CHECK="${SKIP_VRAM_CHECK:-0}"
CPU_LIMIT="${CPU_LIMIT:-8}"
CONTAINER_NAME="embodied_isaac_${JOB_ID}"

is_bounded_uint() {
  local val="${1:-}"
  [[ "${val}" =~ ^[0-9]{1,12}$ ]]
}

query_root_free_kb() {
  local kb
  kb=$(df -BK --output=avail / 2>/dev/null | tail -n 1 | tr -dc '0-9')
  if ! is_bounded_uint "${kb}"; then
    return 1
  fi
  printf '%s' "${kb}"
}

query_hot_cache_mib() {
  if [ -L /tmp/zhiweiw_ov_cache ]; then
    return 1
  fi
  if [ ! -d /tmp/zhiweiw_ov_cache ]; then
    printf '0'
    return 0
  fi
  local du_out mib
  if ! du_out=$(du -sm /tmp/zhiweiw_ov_cache 2>/dev/null); then
    return 1
  fi
  mib=$(printf '%s\n' "${du_out}" | awk 'NR==1 {print $1}' | tr -dc '0-9')
  if ! is_bounded_uint "${mib}"; then
    return 1
  fi
  printf '%s' "${mib}"
}

# 1. Check host / free space (>= 25 GB) before any work
if ! ROOT_FREE_PRE_KB=$(query_root_free_kb); then
  echo "[ERROR] Unable to query host / free space." >&2
  exit 1
fi
ROOT_FREE_GB=$((10#${ROOT_FREE_PRE_KB} / 1048576))
if [ "${ROOT_FREE_GB}" -lt "${MIN_ROOT_FREE_GB}" ]; then
  echo "[ERROR] Host / free space is '${ROOT_FREE_GB}G' (< ${MIN_ROOT_FREE_GB}G guardrail). Aborting." >&2
  exit 1
fi

# 2. Check /tmp/zhiweiw_ov_cache size (<= 8 GB / 8192 MiB), rejecting symlinks, and create writable container HOME
if [ -L /tmp/zhiweiw_ov_cache ]; then
  echo "[ERROR] /tmp/zhiweiw_ov_cache must not be a symlink. Aborting." >&2
  exit 1
fi
mkdir -p "/tmp/zhiweiw_ov_cache/${JOB_ID}/home"
if ! HOT_CACHE_MIB=$(query_hot_cache_mib) || [ "$((10#${HOT_CACHE_MIB}))" -gt "${MAX_HOT_CACHE_MIB}" ]; then
  echo "[ERROR] /tmp/zhiweiw_ov_cache is '${HOT_CACHE_MIB:-unknown} MiB' (> ${MAX_HOT_CACHE_MIB} MiB guardrail). Clean old job caches first." >&2
  exit 1
fi

if ! is_bounded_uint "${CPU_LIMIT}" || [ "$((10#${CPU_LIMIT}))" -lt 1 ] || [ "$((10#${CPU_LIMIT}))" -gt 8 ]; then
  echo "[ERROR] Invalid CPU_LIMIT='${CPU_LIMIT}' (expected integer in [1, 8])." >&2
  exit 1
fi
if ! is_bounded_uint "${MIN_FREE_VRAM_MIB}" || [ "$((10#${MIN_FREE_VRAM_MIB}))" -lt "${HARD_FLOOR_FREE_VRAM_MIB}" ]; then
  echo "[ERROR] MIN_FREE_VRAM_MIB='${MIN_FREE_VRAM_MIB}' violates policy floor (>= ${HARD_FLOOR_FREE_VRAM_MIB} MiB)." >&2
  exit 1
fi
if ! is_bounded_uint "${MIN_RUNTIME_RESERVE_MIB}" || [ "$((10#${MIN_RUNTIME_RESERVE_MIB}))" -lt "${HARD_FLOOR_RESERVE_VRAM_MIB}" ]; then
  echo "[ERROR] MIN_RUNTIME_RESERVE_MIB='${MIN_RUNTIME_RESERVE_MIB}' violates policy floor (>= ${HARD_FLOOR_RESERVE_VRAM_MIB} MiB)." >&2
  exit 1
fi

query_single_gpu_free_mib() {
  local target_gpu="$1"
  local smi_out
  if ! smi_out=$(timeout 5 nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null); then
    return 1
  fi
  local matched
  matched=$(printf '%s\n' "${smi_out}" | awk -F',' -v g="${target_gpu}" '
    $1 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ && ($1+0)==g {
      gsub(/[[:space:]]/, "", $2);
      print $2
    }')
  local n_lines
  n_lines=$(printf '%s\n' "${matched}" | sed '/^$/d' | wc -l | tr -dc '0-9')
  if [ "${n_lines}" != "1" ] || ! is_bounded_uint "${matched}"; then
    return 1
  fi
  printf '%s' "${matched}"
}

# 3. GPU selection (strictly GPU-free + --cpus=8 enforced when SKIP_VRAM_CHECK=1!)
GPU_ARGS=()
if [ "${SKIP_VRAM_CHECK}" = "1" ]; then
  echo "[INFO] CPU-only mode (SKIP_VRAM_CHECK=1, --cpus=${CPU_LIMIT}): launching strictly GPU-free container, host / free: ${ROOT_FREE_GB}G, hot cache: ${HOT_CACHE_MIB}MiB, JOB_ID=${JOB_ID}"
  GPU_ARGS=(-e "NVIDIA_VISIBLE_DEVICES=void" -e "CUDA_VISIBLE_DEVICES=")
else
  if ! is_bounded_uint "${MIN_FREE_VRAM_MIB}" || [ "$((10#${MIN_FREE_VRAM_MIB}))" -lt "${HARD_FLOOR_FREE_VRAM_MIB}" ]; then
    echo "[ERROR] MIN_FREE_VRAM_MIB='${MIN_FREE_VRAM_MIB}' violates policy floor (>= ${HARD_FLOOR_FREE_VRAM_MIB} MiB)." >&2
    exit 1
  fi
  if ! is_bounded_uint "${MIN_RUNTIME_RESERVE_MIB}" || [ "$((10#${MIN_RUNTIME_RESERVE_MIB}))" -lt "${HARD_FLOOR_RESERVE_VRAM_MIB}" ]; then
    echo "[ERROR] MIN_RUNTIME_RESERVE_MIB='${MIN_RUNTIME_RESERVE_MIB}' violates policy floor (>= ${HARD_FLOOR_RESERVE_VRAM_MIB} MiB)." >&2
    exit 1
  fi
  if [ "${GPU_ID}" = "auto" ]; then
    if ! SMI_INIT=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null) || [ -z "${SMI_INIT}" ]; then
      echo "[ERROR] nvidia-smi query failed during auto GPU selection." >&2
      exit 2
    fi
    BEST_ROW=$(printf '%s\n' "${SMI_INIT}" | awk -F',' '
      $1 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ && $2 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ {
        gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2);
        print $1 " " $2
      }' | sort -k2 -nr | head -n 1)
    if [ -z "${BEST_ROW}" ]; then
      echo "[ERROR] No valid GPU rows parsed from nvidia-smi." >&2
      exit 2
    fi
    read -r GPU_ID FREE_MIB <<< "${BEST_ROW}"
  else
    if ! is_bounded_uint "${GPU_ID}"; then
      echo "[ERROR] Invalid GPU_ID='${GPU_ID}' (must be 'auto' or decimal GPU index)." >&2
      exit 1
    fi
    if ! FREE_MIB=$(query_single_gpu_free_mib "${GPU_ID}"); then
      echo "[ERROR] Failed to query single valid VRAM row for GPU ${GPU_ID}." >&2
      exit 2
    fi
  fi
  echo "[INFO] Selected GPU ${GPU_ID} (free VRAM: ${FREE_MIB} MiB), host / free: ${ROOT_FREE_GB}G, hot cache: ${HOT_CACHE_MIB}MiB, JOB_ID=${JOB_ID}"
  if [ "$((10#${FREE_MIB}))" -lt "$((10#${MIN_FREE_VRAM_MIB}))" ]; then
    echo "[WARN] GPU ${GPU_ID} has ${FREE_MIB} MiB free (< ${MIN_FREE_VRAM_MIB} MiB pre-launch requirement to guarantee >= ${MIN_RUNTIME_RESERVE_MIB} MiB runtime reserve). Set SKIP_VRAM_CHECK=1 only for non-GPU CPU/USD checks." >&2
    exit 2
  fi
fi

query_docker_store_bytes() {
  local raw_ids ids sizes total
  if ! raw_ids=$(sg docker -c 'docker images --no-trunc -q 2>/dev/null'); then
    return 1
  fi
  ids=$(printf '%s\n' "${raw_ids}" | sed '/^$/d' | sort -u)
  if [ -z "${ids}" ]; then
    printf '0'
    return 0
  fi
  if ! sizes=$(printf '%s\n' "${ids}" | sg docker -c 'xargs -r docker image inspect --format "{{.Size}}" 2>/dev/null'); then
    return 1
  fi
  total=$(printf '%s\n' "${sizes}" | awk 'BEGIN{s=0} /^[0-9]+$/{s+=$1} END{printf "%.0f", s}')
  if ! is_bounded_uint "${total}"; then
    return 1
  fi
  printf '%s' "${total}"
}

if ! DOCKER_BYTES_PRE=$(query_docker_store_bytes); then
  echo "[ERROR] Unable to query pre-load Docker image store bytes." >&2
  exit 1
fi

# Auto-restore thin container image from NAS archive if host periodic docker-prune removed it
NAS_IMAGE_TAR="/mnt/nas/zhiweiw/envs/docker_images/embodied_sim_u20_v1.tar"
if ! sg docker -c "$(printf 'docker image inspect %q' "${IMAGE_NAME}")" >/dev/null 2>&1; then
  if [ -f "${NAS_IMAGE_TAR}" ]; then
    echo "[INFO] Restoring ${IMAGE_NAME} from ${NAS_IMAGE_TAR}..."
    sg docker -c "$(printf 'docker load -i %q' "${NAS_IMAGE_TAR}")" >/dev/null
  fi
fi

# Re-verify host / free space (>= 25 GB), image size (<= 8 GiB), and Docker store delta (<= 8 GiB) post-load
if ! ROOT_FREE_POST_KB=$(query_root_free_kb); then
  echo "[ERROR] Post-load host / free space check failed." >&2
  exit 1
fi
ROOT_FREE_POST_GB=$((10#${ROOT_FREE_POST_KB} / 1048576))
if ! IMG_SIZE_BYTES=$(sg docker -c "$(printf 'docker image inspect --format {{.Size}} %q' "${IMAGE_NAME}")" 2>/dev/null | tr -dc '0-9') || ! is_bounded_uint "${IMG_SIZE_BYTES}"; then
  echo "[ERROR] Unable to inspect Docker image footprint for '${IMAGE_NAME}'." >&2
  exit 1
fi
if ! DOCKER_BYTES_POST=$(query_docker_store_bytes); then
  echo "[ERROR] Unable to query post-load Docker image store bytes." >&2
  exit 1
fi
DOCKER_DELTA_BYTES=0
if [ "$((10#${DOCKER_BYTES_POST}))" -gt "$((10#${DOCKER_BYTES_PRE}))" ]; then
  DOCKER_DELTA_BYTES=$((10#${DOCKER_BYTES_POST} - 10#${DOCKER_BYTES_PRE}))
fi
MAX_IMAGE_BYTES=$((MAX_DOCKER_DELTA_GB * 1073741824))
if [ "${ROOT_FREE_POST_GB}" -lt "${MIN_ROOT_FREE_GB}" ] || [ "$((10#${IMG_SIZE_BYTES}))" -gt "${MAX_IMAGE_BYTES}" ] || [ "${DOCKER_DELTA_BYTES}" -gt "${MAX_IMAGE_BYTES}" ]; then
  echo "[ERROR] Post-load disk/image guardrail tripped (/ free=${ROOT_FREE_POST_GB}G, min=${MIN_ROOT_FREE_GB}G; image_size=$((10#${IMG_SIZE_BYTES} / 1048576))MiB; docker_delta=$((DOCKER_DELTA_BYTES / 1048576))MiB, max=$((MAX_IMAGE_BYTES / 1048576))MiB)." >&2
  exit 1
fi

# Re-verify GPU free VRAM synchronously right before docker run
if [ "${SKIP_VRAM_CHECK}" != "1" ]; then
  if ! FREE_MIB_PRE=$(query_single_gpu_free_mib "${GPU_ID}"); then
    echo "[ERROR] Pre-launch synchronous nvidia-smi recheck failed for GPU ${GPU_ID}." >&2
    exit 2
  fi
  if [ "$((10#${FREE_MIB_PRE}))" -lt "$((10#${MIN_FREE_VRAM_MIB}))" ]; then
    echo "[WARN] Pre-launch recheck: GPU ${GPU_ID} now has ${FREE_MIB_PRE} MiB free (< ${MIN_FREE_VRAM_MIB} MiB). Aborting safely." >&2
    exit 2
  fi
  GPU_ARGS=(
    --runtime=nvidia
    --gpus "device=${GPU_ID}"
    -e "NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility"
    -e "CUDA_VISIBLE_DEVICES=0"
  )
fi

DOCKER_CMD=(
  docker run --rm
  --name "${CONTAINER_NAME}"
  "${GPU_ARGS[@]}"
  --cpus="${CPU_LIMIT}"
  --memory=48g
  --memory-swap=48g
  --shm-size=4g
  --log-opt max-size=20m
  --log-opt max-file=3
  --network=host
  -u "$(id -u):$(id -g)"
  -e "HOME=/tmp/zhiweiw_ov_cache/${JOB_ID}/home"
  -e "TERM=xterm-256color"
  -e "JOB_ID=${JOB_ID}"
  -e "MIN_FREE_VRAM_MIB=${MIN_FREE_VRAM_MIB}"
  -e "MIN_RUNTIME_RESERVE_MIB=${MIN_RUNTIME_RESERVE_MIB}"
  -e "http_proxy=${http_proxy:-}"
  -e "https_proxy=${https_proxy:-}"
  -e "HTTP_PROXY=${HTTP_PROXY:-}"
  -e "HTTPS_PROXY=${HTTPS_PROXY:-}"
  -e "no_proxy=${no_proxy:-localhost,127.0.0.1}"
  -v /mnt/nas/zhiweiw:/mnt/nas/zhiweiw
  -v /tmp/zhiweiw_ov_cache:/tmp/zhiweiw_ov_cache
  -v /opt/anaconda3:/opt/anaconda3:ro
  -v /mnt/nas/jmao913/EmbodiedSwarm_Research/models:/readonly_models:ro
  -w /mnt/nas/zhiweiw/projects/embodied_sim
)

PARENT_PID=$$
WATCHDOG_PID=""
WATCHDOG_BREACHED=0
BREACH_FILE="/tmp/zhiweiw_ov_cache/${JOB_ID}/guardrail_breach"
rm -f "${BREACH_FILE}" 2>/dev/null || true
trap 'WATCHDOG_BREACHED=1' USR1

trigger_guardrail_abort() {
  local reason="$1"
  ABORTING=1
  kill -USR1 "${PARENT_PID}" 2>/dev/null || true
  { printf '%s\n' "${reason}" > "${BREACH_FILE}"; } 2>/dev/null || true
  echo "[GUARDRAIL ABORT] ${reason}! Killing ${CONTAINER_NAME}." >&2
  local attempt inspect_rc inspect_out inspect_trimmed
  for attempt in $(seq 1 15); do
    sg docker -c "$(printf 'docker kill %q 2>/dev/null || docker rm -f %q 2>/dev/null' "${CONTAINER_NAME}" "${CONTAINER_NAME}")" >/dev/null 2>&1 || true
    inspect_rc=0
    inspect_out=$(sg docker -c "$(printf 'docker inspect -f {{.State.Running}} %q' "${CONTAINER_NAME}")" 2>&1) || inspect_rc=$?
    inspect_trimmed=$(printf '%s' "${inspect_out}" | tr -d '[:space:]')
    if { [ "${inspect_rc}" -eq 0 ] && [ "${inspect_trimmed}" = "false" ]; } || { [ "${inspect_rc}" -ne 0 ] && printf '%s\n' "${inspect_out}" | grep -Eiq 'No such (object|container)'; }; then
      return 0
    fi
    sleep 0.5
  done
  echo "[GUARDRAIL ABORT] ERROR: Failed to confirm termination of ${CONTAINER_NAME} after 15 attempts." >&2
  { printf '%s (container_kill_unconfirmed)\n' "${reason}" > "${BREACH_FILE}"; } 2>/dev/null || true
  return 1
}

wait_watchdog() {
  local rc=0
  if [ -z "${WATCHDOG_PID}" ]; then
    return 0
  fi
  while true; do
    rc=0
    wait "${WATCHDOG_PID}" 2>/dev/null || rc=$?
    if [ "${rc}" -ne 138 ] || ! kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
      break
    fi
  done
  WATCHDOG_RC="${rc}"
}

cleanup_watchdog() {
  if [ -n "${WATCHDOG_PID}" ] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
  fi
}
trap cleanup_watchdog EXIT

# Runtime watchdog monitoring GPU VRAM reserve (if GPU job), / free (>=25GB), and /tmp hot cache (<=8GB)
(
  ABORTING=0
  SLEEP_PID=""
  trap 'if [ -n "${SLEEP_PID:-}" ]; then kill "${SLEEP_PID}" 2>/dev/null || true; fi; if [ "${ABORTING:-0}" -eq 1 ]; then exit 42; else exit 0; fi' TERM
  while true; do
    sleep 2 &
    SLEEP_PID=$!
    wait "${SLEEP_PID}" 2>/dev/null || true
    SLEEP_PID=""
    if ! CUR_ROOT_KB=$(query_root_free_kb) || [ "$((10#${CUR_ROOT_KB} / 1048576))" -lt "${MIN_ROOT_FREE_GB}" ]; then
      trigger_guardrail_abort "Host / free space dropped below ${MIN_ROOT_FREE_GB}G" || true
      exit 42
    fi
    if ! CUR_CACHE_MIB=$(query_hot_cache_mib) || [ "$((10#${CUR_CACHE_MIB}))" -gt "${MAX_HOT_CACHE_MIB}" ]; then
      trigger_guardrail_abort "/tmp/zhiweiw_ov_cache exceeded ${MAX_HOT_CACHE_MIB} MiB" || true
      exit 42
    fi
    if [ "${SKIP_VRAM_CHECK}" != "1" ]; then
      if ! CUR_FREE=$(query_single_gpu_free_mib "${GPU_ID}"); then
        trigger_guardrail_abort "nvidia-smi query failed (fail-closed watchdog)" || true
        exit 42
      fi
      if [ "$((10#${CUR_FREE}))" -lt "$((10#${MIN_RUNTIME_RESERVE_MIB}))" ]; then
        trigger_guardrail_abort "GPU ${GPU_ID} free VRAM is '${CUR_FREE}' MiB (< ${MIN_RUNTIME_RESERVE_MIB} MiB reserve)" || true
        exit 42
      fi
    fi
  done
) &
WATCHDOG_PID=$!

RUN_RC=0
if [ "$#" -eq 0 ]; then
  sg docker -c "$(printf '%q ' "${DOCKER_CMD[@]}" -it -- "${IMAGE_NAME}" bash -lc 'source /mnt/nas/zhiweiw/projects/embodied_sim/configs/env_vars.sh && exec bash')" || RUN_RC=$?
else
  USER_CMD="$*"
  sg docker -c "$(printf '%q ' "${DOCKER_CMD[@]}" -- "${IMAGE_NAME}" bash -lc "source /mnt/nas/zhiweiw/projects/embodied_sim/configs/env_vars.sh && ${USER_CMD}")" || RUN_RC=$?
fi

WATCHDOG_RC=0
if [ "${WATCHDOG_BREACHED}" -eq 1 ] || [ -f "${BREACH_FILE}" ]; then
  wait_watchdog
  WATCHDOG_PID=""
  BREACH_MSG="USR1_or_ENOSPC_watchdog_abort"
  if [ -f "${BREACH_FILE}" ]; then
    BREACH_MSG=$(tr '\n' ' ' < "${BREACH_FILE}" 2>/dev/null || printf 'guardrail_breach')
  fi
  echo "[ERROR] Runtime guardrail breach recorded (${BREACH_MSG}); failing closed with rc=125." >&2
  exit 125
fi

if [ -n "${WATCHDOG_PID}" ]; then
  kill "${WATCHDOG_PID}" 2>/dev/null || true
  wait_watchdog
  WATCHDOG_PID=""
fi
if [ "${WATCHDOG_RC}" -eq 42 ] || [ "${WATCHDOG_BREACHED}" -eq 1 ] || [ -f "${BREACH_FILE}" ]; then
  BREACH_MSG="USR1_or_ENOSPC_watchdog_abort"
  if [ -f "${BREACH_FILE}" ]; then
    BREACH_MSG=$(tr '\n' ' ' < "${BREACH_FILE}" 2>/dev/null || printf 'guardrail_breach')
  fi
  echo "[ERROR] Runtime guardrail breach recorded (${BREACH_MSG}); failing closed with rc=125." >&2
  exit 125
fi
exit "${RUN_RC}"
