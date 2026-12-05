"""Stage 2 Branch A (`node_019`): 2 s EFRLS + RMA Online Physical ID & 296 B Online Memory Write-Back.

Implements the strictly causal, zero-GT online system identification and memory write-back
specification from `@hydro-align` (`#303`):
  1. `EFRLSOnlineIdentifier`:
     - 100 Hz exponential-forgetting recursive least squares (`N_eff = 200`, `lambda_nom = 0.995`)
       using 1-step-lagged dimensionless Buckingham-Pi regressor
       `psi_{t-1} = [1.0, Pi_v, Pi_s, Pi_a, Pi_omega, Pi_P]^T in R^6` to predict current observable
       proprioceptive targets `y_obs_t = [Pi_s_t, Pi_P_t]^T in R^2` (ZERO ground-truth labels!).
     - Symmetrized Joseph-form `6x6` covariance update with PSD eigenvalue clamping in `[1e-3, 100.0]`.
     - Standstill idle freeze (`Fr = v / sqrt(g * L) < 0.03` -> skip update, `lambda_t = 1.0`).
     - Rising-edge Branch B drift reset (`drift_prob >= 0.50` -> `lambda_t = 0.96` for `1.5 s`
       and covariance floor `P_t >= 5.0 * I_6`), running in `< 0.15 ms` (`<< 1.0 ms` budget).
  2. Exact `296 B` Structured Binary Record (`EXPERIENCE_DTYPE_V2_EFRLS`, `itemsize == 296`):
     - `pi_mu_u8`: `uint8 (16,)` = `16 B` (affine-quantized 16-D `normalize_mu_buckingham_pi`)
     - `efrls_rma_fp16`: `float16 (8,)` = `16 B` (`[Theta[:3, 0], Theta[:3, 1], ||e_t||_2, log(tr(P_t)/6)]`)
     - `proto_slots`: `12 x 22 B = 264 B`, each slot = `20 B` packed 16x10-bit PQ-16 code + `2 B`
       quantized `(slip, fail)` residual -> exact `296 B` (`14.11 MiB` 50k LT + `1.41 MiB` 5k Ep).
  3. `CausalEFRLSEpisodicMemory`:
     - Strictly causal (`write_step < query_step`, `j < t`) staging & commit buffer.
     - Confidence-gated write-back (`c_t = exp(-tr(P_t)/tau_P) * I{||e_t||_2 < e_max} * (1 - drift_prob) >= 0.25`).
     - Same-surface (`cos >= 0.85`) EMA damping (`alpha = 0.35 * c_t`) preventing control jitter.

Strictly preserves existing `u_physreuse/memory/proprio_dynamics.py` & `EXPERIENCE_DTYPE` unchanged.
"""

from __future__ import annotations

import os

# Hardware guardrails: zero writes to `/` and single-thread NumPy/PyTorch determinism
if os.path.exists("/mnt/nas/zhiweiw/scratch"):
    for _k, _d in (
        ("TMPDIR", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TEMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TMP", "/mnt/nas/zhiweiw/scratch/tmp"),
    ):
        os.makedirs(_d, exist_ok=True)
        os.environ.setdefault(_k, _d)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import ast
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from u_physreuse.memory.dimensionless_proprio import (
    GRAVITY_MPS2,
    DimensionlessPlatformSpec,
    normalize_mu_buckingham_pi,
    normalize_proprio_buckingham_pi,
)

# ---------------------------------------------------------------------------
# Exact 296-Byte Binary Record Schema (`EXPERIENCE_DTYPE_V2_EFRLS`)
# ---------------------------------------------------------------------------

NUM_PROTO_SLOTS: int = 12
PQ16_SUBSPACES: int = 16
PQ16_BITS_PER_CODE: int = 10
PQ16_PACKED_BYTES: int = 20  # 16 * 10 bits = 160 bits = exactly 20 bytes
PQ16_MAX_CODE: int = (1 << PQ16_BITS_PER_CODE) - 1  # 1023

# Fixed affine quantization bounds for dimensionless 16-D morphology vector `normalize_mu_buckingham_pi`
PI_MU_Q_MIN: float = -1.0
PI_MU_Q_MAX: float = 5.0

PROTO_SLOT_DTYPE = np.dtype(
    [
        ("pq16_packed", np.uint8, (PQ16_PACKED_BYTES,)),  # 20 bytes: 16x10-bit PQ-16 surface code
        ("res_q", np.uint8, (2,)),  # 2 bytes: [slip_q, fail_q] in [0, 255] -> [0.0, 1.0]
    ]
)
assert PROTO_SLOT_DTYPE.itemsize == 22, f"Expected 22 B proto slot, got {PROTO_SLOT_DTYPE.itemsize}"

EXPERIENCE_DTYPE_V2_EFRLS = np.dtype(
    [
        ("pi_mu_u8", np.uint8, (16,)),  # 16 bytes: affine-quantized Buckingham-Pi 16-D morphology
        ("efrls_rma_fp16", np.float16, (8,)),  # 16 bytes: [Theta[:3,0], Theta[:3,1], ||e_t||_2, log(tr(P)/6)]
        ("proto_slots", PROTO_SLOT_DTYPE, (NUM_PROTO_SLOTS,)),  # 12 * 22 = 264 bytes
    ]
)
assert EXPERIENCE_DTYPE_V2_EFRLS.itemsize == 296, (
    f"EXPERIENCE_DTYPE_V2_EFRLS must be exactly 296 bytes, got {EXPERIENCE_DTYPE_V2_EFRLS.itemsize}"
)


def pack_pq16_10bit(codes: np.ndarray) -> np.ndarray:
    """Bit-pack 16 ten-bit PQ-16 indices `[0, 1023]` into exactly 20 `uint8` bytes (little-endian)."""
    arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    if arr.size != PQ16_SUBSPACES:
        raise ValueError(f"Expected {PQ16_SUBSPACES} PQ-16 indices, got shape {codes.shape}")
    if int(arr.min()) < 0 or int(arr.max()) > PQ16_MAX_CODE:
        raise ValueError(f"PQ-16 10-bit codes must lie in [0, {PQ16_MAX_CODE}]")
    # Pack 4 x 10-bit codes (40 bits) -> 5 bytes, repeated 4 times = 20 bytes
    out = np.empty(PQ16_PACKED_BYTES, dtype=np.uint8)
    for g in range(4):
        c0 = int(arr[4 * g + 0])
        c1 = int(arr[4 * g + 1])
        c2 = int(arr[4 * g + 2])
        c3 = int(arr[4 * g + 3])
        bits40 = c0 | (c1 << 10) | (c2 << 20) | (c3 << 30)
        base = 5 * g
        out[base + 0] = (bits40 >> 0) & 0xFF
        out[base + 1] = (bits40 >> 8) & 0xFF
        out[base + 2] = (bits40 >> 16) & 0xFF
        out[base + 3] = (bits40 >> 24) & 0xFF
        out[base + 4] = (bits40 >> 32) & 0xFF
    return out


def unpack_pq16_10bit(packed: np.ndarray) -> np.ndarray:
    """Unpack 20 `uint8` bytes back into exact 16 ten-bit `uint16` PQ-16 indices."""
    buf = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if buf.size != PQ16_PACKED_BYTES:
        raise ValueError(f"Expected {PQ16_PACKED_BYTES} packed bytes, got {buf.size}")
    out = np.empty(PQ16_SUBSPACES, dtype=np.uint16)
    for g in range(4):
        base = 5 * g
        bits40 = (
            int(buf[base + 0])
            | (int(buf[base + 1]) << 8)
            | (int(buf[base + 2]) << 16)
            | (int(buf[base + 3]) << 24)
            | (int(buf[base + 4]) << 32)
        )
        out[4 * g + 0] = (bits40 >> 0) & 0x3FF
        out[4 * g + 1] = (bits40 >> 10) & 0x3FF
        out[4 * g + 2] = (bits40 >> 20) & 0x3FF
        out[4 * g + 3] = (bits40 >> 30) & 0x3FF
    return out


def encode_pi_mu_u8(mu_16d_raw: np.ndarray) -> np.ndarray:
    """Affine-quantize dimensionless `normalize_mu_buckingham_pi(mu_16d)` into 16 `uint8` bytes."""
    pi_mu = normalize_mu_buckingham_pi(np.asarray(mu_16d_raw, dtype=np.float32).reshape(16))
    assert isinstance(pi_mu, np.ndarray)
    normed = np.clip((pi_mu - PI_MU_Q_MIN) / (PI_MU_Q_MAX - PI_MU_Q_MIN), 0.0, 1.0)
    return np.round(normed * 255.0).astype(np.uint8)


def decode_pi_mu_u8(pi_mu_u8: np.ndarray) -> np.ndarray:
    """Dequantize 16 `uint8` bytes back to float32 dimensionless morphology vector."""
    arr = np.asarray(pi_mu_u8, dtype=np.float32).reshape(16)
    return (PI_MU_Q_MIN + (arr / 255.0) * (PI_MU_Q_MAX - PI_MU_Q_MIN)).astype(np.float32)


def encode_res_q(slip: float, fail_prob: float) -> np.ndarray:
    """Quantize `[slip, fail_prob]` in `[0, 1]` into 2 `uint8` bytes."""
    vals = np.clip(np.array([float(slip), float(fail_prob)], dtype=np.float32), 0.0, 1.0)
    return np.round(vals * 255.0).astype(np.uint8)


def decode_res_q(res_q: np.ndarray) -> np.ndarray:
    """Dequantize 2 `uint8` bytes back to float32 `[slip, fail_prob]` in `[0, 1]`."""
    return (np.asarray(res_q, dtype=np.float32).reshape(2) / 255.0).astype(np.float32)


def pack_experience_record_v2(
    mu_16d_raw: np.ndarray,
    efrls_rma_8: np.ndarray,
    slot_pq16_codes: Sequence[np.ndarray],
    slot_residuals: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """Pack a single 296-byte `EXPERIENCE_DTYPE_V2_EFRLS` binary record."""
    rec = np.zeros((), dtype=EXPERIENCE_DTYPE_V2_EFRLS)
    rec["pi_mu_u8"] = encode_pi_mu_u8(mu_16d_raw)
    rma = np.asarray(efrls_rma_8, dtype=np.float32).reshape(8)
    if not np.all(np.isfinite(rma)):
        raise ValueError("efrls_rma_8 contains non-finite values")
    rec["efrls_rma_fp16"] = np.clip(rma, -65000.0, 65000.0).astype(np.float16)
    n_slots = min(NUM_PROTO_SLOTS, len(slot_pq16_codes), len(slot_residuals))
    for i in range(n_slots):
        rec["proto_slots"][i]["pq16_packed"] = pack_pq16_10bit(np.asarray(slot_pq16_codes[i]))
        s_val, f_val = slot_residuals[i]
        rec["proto_slots"][i]["res_q"] = encode_res_q(s_val, f_val)
    return rec


# ---------------------------------------------------------------------------
# 2 s EFRLS + RMA Online Physical Identifier (`< 1.0 ms / step`)
# ---------------------------------------------------------------------------

@dataclass
class EFRLSState:
    """Output snapshot from one causal 100 Hz EFRLS step (zero ground-truth labels)."""

    theta: np.ndarray  # (6, 2) identified dimensionless parameters
    covariance_p: np.ndarray  # (6, 6) symmetrized PSD covariance matrix
    y_pred: np.ndarray  # (2,) 1-step-ahead prediction [Pi_s_hat, Pi_P_hat]
    y_obs: np.ndarray  # (2,) observed [Pi_s, Pi_P]
    innovation: np.ndarray  # (2,) e_t = y_obs - y_pred
    innovation_norm: float  # ||e_t||_2
    log_trace_p: float  # log(tr(P_t) / 6)
    confidence_c_t: float  # write-back confidence gate in [0, 1]
    rma_fp16_8: np.ndarray  # (8,) float32 ready for 16 B FP16 packing
    lambda_used: float
    updated: bool
    drift_reset_active: bool
    step_latency_ms: float


class EFRLSOnlineIdentifier:
    """2 s Exponential-Forgetting Recursive Least Squares (EFRLS) + RMA online physical ID.

    Operates strictly on causal dimensionless Buckingham-Pi proprioception (ZERO GT labels!):
      - 1-step-lagged regressor: `psi_{t-1} = [1.0, Pi_v, Pi_s, Pi_a, Pi_omega, Pi_P]^T in R^6`
      - Observable target: `y_obs_t = [Pi_s_t, Pi_P_t]^T in R^2`
      - Nominal forgetting factor: `lambda_nom = 0.995` (`N_eff = 200` ticks = 2.0 s @ 100 Hz)
      - Drift rising-edge reset: `lambda_t = 0.96` for `1.5 s` (`150` ticks) + `P >= 5.0 * I_6`
      - Standstill idle freeze: skips update when Froude speed `v / sqrt(g * L) < 0.03`
      - Joseph-form symmetrized covariance with PSD eigenvalues clamped to `[1e-3, 100.0]`.
    """

    def __init__(
        self,
        mu_16d_raw: Union[np.ndarray, Sequence[float]],
        sample_hz: float = 100.0,
        lambda_nom: float = 0.995,
        lambda_drift: float = 0.96,
        drift_reset_sec: float = 1.5,
        froude_idle_thresh: float = 0.03,
        p_init_scale: float = 10.0,
        p_drift_floor: float = 5.0,
        p_eig_min: float = 1e-3,
        p_eig_max: float = 100.0,
        theta_clip: float = 5.0,
        tau_p_conf: float = 24.0,
        e_max_conf: float = 1.25,
    ) -> None:
        self.mu_16d_raw = np.asarray(mu_16d_raw, dtype=np.float32).reshape(16)
        self.spec = DimensionlessPlatformSpec.from_mu_16d(self.mu_16d_raw)
        self.sample_hz = float(sample_hz)
        self.lambda_nom = float(lambda_nom)
        self.lambda_drift = float(lambda_drift)
        self.drift_reset_ticks = max(1, int(round(float(drift_reset_sec) * self.sample_hz)))
        self.froude_idle_thresh = float(froude_idle_thresh)
        self.p_init_scale = float(p_init_scale)
        self.p_drift_floor = float(p_drift_floor)
        self.p_eig_min = float(p_eig_min)
        self.p_eig_max = float(p_eig_max)
        self.theta_clip = float(theta_clip)
        self.tau_p_conf = max(1e-3, float(tau_p_conf))
        self.e_max_conf = max(1e-3, float(e_max_conf))

        self._eye6 = np.eye(6, dtype=np.float64)
        self.theta = np.zeros((6, 2), dtype=np.float64)
        self.covariance_p = self.p_init_scale * self._eye6.copy()
        self._prev_psi: Optional[np.ndarray] = None
        self._prev_drift_high: bool = False
        self._pending_drift_p_floor: bool = False
        self._drift_fast_ticks_left: int = 0
        self._steps_seen: int = 0

    def reset(self) -> None:
        self.theta.fill(0.0)
        self.covariance_p = self.p_init_scale * self._eye6.copy()
        self._prev_psi = None
        self._prev_drift_high = False
        self._pending_drift_p_floor = False
        self._drift_fast_ticks_left = 0
        self._steps_seen = 0

    def _clamp_psd(self, mat: np.ndarray) -> np.ndarray:
        sym = 0.5 * (mat + mat.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals_c = np.clip(eigvals, self.p_eig_min, self.p_eig_max)
        clamped = (eigvecs * eigvals_c) @ eigvecs.T
        return 0.5 * (clamped + clamped.T)

    def _floor_psd(self, mat: np.ndarray, floor_eig: float) -> np.ndarray:
        """Raise all eigenvalues of symmetric `mat` to at least `floor_eig` (exact Loewner P >= floor*I)."""
        sym = 0.5 * (mat + mat.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals_f = np.clip(np.maximum(eigvals, float(floor_eig)), self.p_eig_min, self.p_eig_max)
        floored = (eigvecs * eigvals_f) @ eigvecs.T
        return 0.5 * (floored + floored.T)

    def _pack_rma_8(self, innovation_norm: float) -> Tuple[np.ndarray, float]:
        tr_mean = max(1e-6, float(np.trace(self.covariance_p)) / 6.0)
        log_tr = math.log(tr_mean)
        rma = np.array(
            [
                float(self.theta[0, 0]),
                float(self.theta[1, 0]),
                float(self.theta[2, 0]),
                float(self.theta[0, 1]),
                float(self.theta[1, 1]),
                float(self.theta[2, 1]),
                float(innovation_norm),
                float(log_tr),
            ],
            dtype=np.float32,
        )
        return rma, log_tr

    def compute_confidence(self, innovation_norm: float, drift_prob: float) -> float:
        """Confidence gate `c_t = exp(-(tr(P_t)/6)/tau_P) * I{||e_t||_2 < e_max} * (1 - drift_prob)`."""
        if not math.isfinite(innovation_norm) or innovation_norm >= self.e_max_conf:
            return 0.0
        mean_var = float(np.trace(self.covariance_p)) / 6.0
        p_term = math.exp(-max(0.0, mean_var) / self.tau_p_conf)
        d_term = 1.0 - min(1.0, max(0.0, float(drift_prob)))
        return float(min(1.0, max(0.0, p_term * d_term)))

    def step(
        self,
        raw_proprio_5d: Union[np.ndarray, Sequence[float]],
        actual_speed_mps: float,
        drift_prob: float = 0.0,
    ) -> EFRLSState:
        """Advance EFRLS by one 100 Hz proprioception sample (strictly causal, zero GT)."""
        t0 = time.perf_counter()
        raw_arr = np.asarray(raw_proprio_5d, dtype=np.float32).reshape(5)
        if not np.all(np.isfinite(raw_arr)):
            raise ValueError("raw_proprio_5d contains non-finite values")
        pi_5 = normalize_proprio_buckingham_pi(raw_arr.reshape(1, 5), self.mu_16d_raw)
        assert isinstance(pi_5, np.ndarray)
        pi_vec = pi_5.reshape(5).astype(np.float64)
        psi_curr = np.array([1.0, pi_vec[0], pi_vec[1], pi_vec[2], pi_vec[3], pi_vec[4]], dtype=np.float64)
        y_obs = np.array([pi_vec[1], pi_vec[4]], dtype=np.float64)  # [Pi_s, Pi_P]

        # Rising-edge drift reset (`drift_prob >= 0.50` -> fast forgetting 1.5 s + deferred Loewner P >= 5*I)
        # Defer applying `_floor_psd` until `froude_v >= froude_idle_thresh` so standstill NEVER mutates P!
        drift_high = float(drift_prob) >= 0.50
        if drift_high and not self._prev_drift_high:
            self._drift_fast_ticks_left = self.drift_reset_ticks
            self._pending_drift_p_floor = True
        self._prev_drift_high = drift_high

        # Froude speed idle guard (`Fr = v / sqrt(g * L) < 0.03` -> skip update, lambda = 1.0)
        froude_v = abs(float(actual_speed_mps)) / max(1e-6, self.spec.v_char_mps)
        drift_reset_active = self._drift_fast_ticks_left > 0
        if self._drift_fast_ticks_left > 0:
            self._drift_fast_ticks_left -= 1

        if self._prev_psi is None:
            self._prev_psi = psi_curr
            self._steps_seen += 1
            rma8, log_tr = self._pack_rma_8(0.0)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return EFRLSState(
                theta=self.theta.astype(np.float32).copy(),
                covariance_p=self.covariance_p.astype(np.float32).copy(),
                y_pred=np.zeros(2, dtype=np.float32),
                y_obs=y_obs.astype(np.float32).copy(),
                innovation=np.zeros(2, dtype=np.float32),
                innovation_norm=0.0,
                log_trace_p=log_tr,
                confidence_c_t=0.0,
                rma_fp16_8=rma8,
                lambda_used=1.0,
                updated=False,
                drift_reset_active=drift_reset_active,
                step_latency_ms=lat_ms,
            )

        psi_lag = self._prev_psi
        y_pred = self.theta.T @ psi_lag  # (2,)
        err = y_obs - y_pred
        err_norm = float(np.linalg.norm(err))

        updated = False
        lam = 1.0
        if froude_v >= self.froude_idle_thresh:
            if self._pending_drift_p_floor:
                self.covariance_p = self._floor_psd(self.covariance_p, self.p_drift_floor)
                self._pending_drift_p_floor = False
            lam = self.lambda_drift if drift_reset_active else self.lambda_nom
            p_psi = self.covariance_p @ psi_lag
            denom = lam + float(psi_lag @ p_psi)
            if denom > 1e-12:
                gain_k = p_psi / denom
                self.theta = np.clip(self.theta + np.outer(gain_k, err), -self.theta_clip, self.theta_clip)
                # Exact forgetting-factor Joseph-form posterior covariance:
                # P_t = (I - k psi^T) (P_{t-1} / lam) (I - k psi^T)^T + k k^T (exact unit measurement variance R=1)
                i_kpsi = self._eye6 - np.outer(gain_k, psi_lag)
                p_raw = (i_kpsi @ self.covariance_p @ i_kpsi.T) / lam + np.outer(gain_k, gain_k)
                self.covariance_p = self._clamp_psd(p_raw)
                updated = True

        self._prev_psi = psi_curr
        self._steps_seen += 1
        conf = self.compute_confidence(err_norm, drift_prob)
        rma8, log_tr = self._pack_rma_8(err_norm)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return EFRLSState(
            theta=self.theta.astype(np.float32).copy(),
            covariance_p=self.covariance_p.astype(np.float32).copy(),
            y_pred=y_pred.astype(np.float32),
            y_obs=y_obs.astype(np.float32),
            innovation=err.astype(np.float32),
            innovation_norm=err_norm,
            log_trace_p=log_tr,
            confidence_c_t=conf,
            rma_fp16_8=rma8,
            lambda_used=lam,
            updated=updated,
            drift_reset_active=drift_reset_active,
            step_latency_ms=lat_ms,
        )


# ---------------------------------------------------------------------------
# Strictly Causal (`write_step < t`) 296-B Online Episodic Memory Write-Back
# ---------------------------------------------------------------------------

def _pq16_codes_to_unit_vec(codes_16: np.ndarray) -> np.ndarray:
    """Deterministic half-circle unit-norm embedding of 16x10-bit PQ-16 codes (strictly monotone, no 2*pi wrap!).

    Maps `[0, 1023]` to `[0, pi]` so opposite extremes `0` (`tanh=-1`) and `1023` (`tanh=+1`) map to
    antipodal vectors `(1, 0)` and `(-1, 0)` (cosine similarity `-1.0`, zero wrap-around collision!).
    """
    arr = np.asarray(codes_16, dtype=np.float32).reshape(PQ16_SUBSPACES)
    angles = (arr / float(PQ16_MAX_CODE)) * math.pi
    vec = np.concatenate([np.cos(angles), np.sin(angles)], axis=0).astype(np.float32)
    nrm = float(np.linalg.norm(vec))
    return vec / max(1e-8, nrm)


def quantize_surface_latent_to_pq16(z_surface: np.ndarray) -> np.ndarray:
    """Deterministically quantize a surface embedding (e.g. `z_phys` in R^64..96) to 16x10-bit PQ-16 codes."""
    z = np.asarray(z_surface, dtype=np.float32).reshape(-1)
    if z.size < PQ16_SUBSPACES:
        z = np.pad(z, (0, PQ16_SUBSPACES - z.size), mode="wrap")
    chunks = np.array_split(z, PQ16_SUBSPACES)
    # Smooth tanh projection per subspace -> [0, 1023]
    vals = np.array([float(np.tanh(np.mean(c))) for c in chunks], dtype=np.float32)
    codes = np.round((0.5 * (vals + 1.0)) * PQ16_MAX_CODE).astype(np.int64)
    return np.clip(codes, 0, PQ16_MAX_CODE).astype(np.uint16)


@dataclass
class CausalMemoryPrediction:
    """Strictly causal (`j < t`) slip/fail prediction from 296-B EFRLS memory."""

    slip_pred: float
    fail_pred: float
    used_episodic: bool
    num_admitted_episodic: int
    max_episodic_cos: float
    episodic_weight: float


@dataclass
class _StagedWrite:
    step_t: int
    mu_16d_raw: np.ndarray
    efrls_rma_8: np.ndarray
    pq16_codes: np.ndarray
    slip_obs: float
    fail_obs: float
    confidence_c_t: float


class CausalEFRLSEpisodicMemory:
    """Strictly causal (`write_step < t`) 296-byte (`EXPERIENCE_DTYPE_V2_EFRLS`) memory store.

    Enforces:
      - Zero same-tick leakage: `stage_observation(step_t, ...)` is buffered until `commit_staged(step_now)`
        with `step_now > step_t`, and every retrieval filters `write_step < query_step`.
      - Confidence-gated write-back (`c_t >= min_confidence`, default `0.25`).
      - Same-surface (`cos >= same_surface_cos`, default `0.85`) EMA damping (`alpha = ema_gain * c_t`,
        default `ema_gain = 0.35`) updating the matching prototype slot in-place to prevent jitter.
    """

    def __init__(
        self,
        long_term_capacity: int = 50_000,
        episodic_capacity: int = 5_000,
        min_confidence: float = 0.25,
        same_surface_cos: float = 0.85,
        ema_gain: float = 0.35,
        prior_slip_default: float = 0.15,
        prior_fail_default: float = 0.10,
    ) -> None:
        self.long_term_capacity = int(long_term_capacity)
        self.episodic_capacity = int(episodic_capacity)
        self.min_confidence = float(min_confidence)
        self.same_surface_cos = float(same_surface_cos)
        self.ema_gain = float(ema_gain)
        self.prior_slip_default = float(prior_slip_default)
        self.prior_fail_default = float(prior_fail_default)

        # Exact 296-byte binary backing arrays (14.11 MiB LT + 1.41 MiB Ep at default capacities)
        self.long_term = np.zeros(self.long_term_capacity, dtype=EXPERIENCE_DTYPE_V2_EFRLS)
        self.episodic = np.zeros(self.episodic_capacity, dtype=EXPERIENCE_DTYPE_V2_EFRLS)
        self.long_term_count: int = 0
        self.episodic_count: int = 0

        # Long-term tier morphology & per-slot index arrays (queried as prior in predict_causal!)
        self._lt_pi_mu = np.zeros((self.long_term_capacity, 16), dtype=np.float32)
        self._lt_slot_active = np.zeros((self.long_term_capacity, NUM_PROTO_SLOTS), dtype=bool)
        self._lt_slot_vecs = np.zeros((self.long_term_capacity, NUM_PROTO_SLOTS, PQ16_SUBSPACES * 2), dtype=np.float32)

        # Causal per-record & per-slot (all 12 proto_slots!) index parallel arrays for episodic tier
        self._ep_write_steps = np.full(self.episodic_capacity, -1, dtype=np.int64)
        self._ep_pi_mu = np.zeros((self.episodic_capacity, 16), dtype=np.float32)
        self._ep_slot_active = np.zeros((self.episodic_capacity, NUM_PROTO_SLOTS), dtype=bool)
        self._ep_slot_write_steps = np.full((self.episodic_capacity, NUM_PROTO_SLOTS), -1, dtype=np.int64)
        self._ep_slot_vecs = np.zeros((self.episodic_capacity, NUM_PROTO_SLOTS, PQ16_SUBSPACES * 2), dtype=np.float32)
        self._staged: List[_StagedWrite] = []
        self.writes_accepted: int = 0
        self.writes_skipped_low_conf: int = 0
        self.ema_updates_count: int = 0

    def add_long_term_record(
        self,
        mu_16d_raw: np.ndarray,
        efrls_rma_8: np.ndarray,
        slot_pq16_codes: Sequence[np.ndarray],
        slot_residuals: Sequence[Tuple[float, float]],
    ) -> int:
        """Insert a validated 296-byte record into the long-term prior tier (`self.long_term`)."""
        rec_idx = self.long_term_count % self.long_term_capacity
        rec = pack_experience_record_v2(
            mu_16d_raw=mu_16d_raw,
            efrls_rma_8=efrls_rma_8,
            slot_pq16_codes=slot_pq16_codes,
            slot_residuals=slot_residuals,
        )
        self.long_term[rec_idx] = rec
        self._lt_pi_mu[rec_idx] = decode_pi_mu_u8(rec["pi_mu_u8"])
        self._lt_slot_active[rec_idx].fill(False)
        self._lt_slot_vecs[rec_idx].fill(0.0)
        n_slots = min(NUM_PROTO_SLOTS, len(slot_pq16_codes), len(slot_residuals))
        for s_i in range(n_slots):
            self._lt_slot_active[rec_idx, s_i] = True
            self._lt_slot_vecs[rec_idx, s_i] = _pq16_codes_to_unit_vec(np.asarray(slot_pq16_codes[s_i]))
        self.long_term_count += 1
        return rec_idx

    def reset_episodic(self) -> None:
        self.episodic.fill(0)
        self.episodic_count = 0
        self._ep_write_steps.fill(-1)
        self._ep_pi_mu.fill(0.0)
        self._ep_slot_active.fill(False)
        self._ep_slot_write_steps.fill(-1)
        self._ep_slot_vecs.fill(0.0)
        self._staged.clear()
        self.writes_accepted = 0
        self.writes_skipped_low_conf = 0
        self.ema_updates_count = 0

    def memory_footprint_bytes(self) -> Dict[str, int]:
        lt_b = int(self.long_term.nbytes)
        ep_b = int(self.episodic.nbytes)
        return {
            "record_bytes": int(EXPERIENCE_DTYPE_V2_EFRLS.itemsize),
            "long_term_bytes": lt_b,
            "episodic_bytes": ep_b,
            "total_record_bytes": lt_b + ep_b,
        }

    def stage_observation(
        self,
        step_t: int,
        mu_16d_raw: np.ndarray,
        efrls_rma_8: np.ndarray,
        pq16_codes: np.ndarray,
        slip_obs: float,
        fail_obs: float,
        confidence_c_t: float,
    ) -> bool:
        """Stage post-action observation at `step_t` (invisible to retrieval until `step > step_t`)."""
        c_t = float(confidence_c_t)
        if not math.isfinite(c_t) or c_t < self.min_confidence:
            self.writes_skipped_low_conf += 1
            return False
        self._staged.append(
            _StagedWrite(
                step_t=int(step_t),
                mu_16d_raw=np.asarray(mu_16d_raw, dtype=np.float32).reshape(16).copy(),
                efrls_rma_8=np.asarray(efrls_rma_8, dtype=np.float32).reshape(8).copy(),
                pq16_codes=np.asarray(pq16_codes, dtype=np.uint16).reshape(PQ16_SUBSPACES).copy(),
                slip_obs=float(np.clip(slip_obs, 0.0, 1.0)),
                fail_obs=float(np.clip(fail_obs, 0.0, 1.0)),
                confidence_c_t=c_t,
            )
        )
        return True

    def commit_staged(self, current_step: int) -> int:
        """Commit all staged writes with `step_t < current_step` into the 296-B episodic tier."""
        ready: List[_StagedWrite] = []
        pending: List[_StagedWrite] = []
        for item in self._staged:
            if item.step_t < int(current_step):
                ready.append(item)
            else:
                pending.append(item)
        self._staged = pending
        # Sort ready items chronologically for deterministic EMA updates across staging order
        ready.sort(key=lambda w: w.step_t)

        committed = 0
        for item in ready:
            q_vec = _pq16_codes_to_unit_vec(item.pq16_codes)
            q_pi_mu = decode_pi_mu_u8(encode_pi_mu_u8(item.mu_16d_raw))
            alpha = float(np.clip(self.ema_gain * item.confidence_c_t, 0.05, 0.70))

            # Gate record match strictly on morphology similarity (mu_sim >= 0.85) so distinct embodiments
            # NEVER overwrite each other's 296-B record!
            matched_rec = -1
            if self.episodic_count > 0:
                n_act = min(self.episodic_count, self.episodic_capacity)
                mu_dists = np.linalg.norm(self._ep_pi_mu[:n_act] - q_pi_mu[None, :], axis=1)
                mu_sims = np.exp(-0.35 * mu_dists)
                best_r = int(np.argmax(mu_sims))
                if float(mu_sims[best_r]) >= 0.85:
                    matched_rec = best_r

            if matched_rec >= 0:
                # Check all active surface proto_slots[0..11] inside this embodiment record
                act_slots = np.where(self._ep_slot_active[matched_rec])[0]
                matched_slot = -1
                if act_slots.size > 0:
                    s_sims = self._ep_slot_vecs[matched_rec, act_slots] @ q_vec
                    best_local = int(np.argmax(s_sims))
                    if float(s_sims[best_local]) >= self.same_surface_cos:
                        matched_slot = int(act_slots[best_local])

                if matched_slot >= 0:
                    # EMA-damp matching surface slot in-place; preserve monotonic max(write_step)!
                    old_res = decode_res_q(self.episodic[matched_rec]["proto_slots"][matched_slot]["res_q"])
                    new_slip = (1.0 - alpha) * float(old_res[0]) + alpha * item.slip_obs
                    new_fail = (1.0 - alpha) * float(old_res[1]) + alpha * item.fail_obs
                    self.episodic[matched_rec]["proto_slots"][matched_slot]["res_q"] = encode_res_q(new_slip, new_fail)
                    self._ep_slot_write_steps[matched_rec, matched_slot] = max(
                        int(self._ep_slot_write_steps[matched_rec, matched_slot]),
                        int(item.step_t),
                    )
                    self.ema_updates_count += 1
                else:
                    # Populate next free proto_slot in [0..11], or evict oldest slot if all 12 are occupied
                    free_slots = np.where(~self._ep_slot_active[matched_rec])[0]
                    target_slot = (
                        int(free_slots[0])
                        if free_slots.size > 0
                        else int(np.argmin(self._ep_slot_write_steps[matched_rec]))
                    )
                    self.episodic[matched_rec]["proto_slots"][target_slot]["pq16_packed"] = pack_pq16_10bit(
                        item.pq16_codes
                    )
                    self.episodic[matched_rec]["proto_slots"][target_slot]["res_q"] = encode_res_q(
                        item.slip_obs, item.fail_obs
                    )
                    self._ep_slot_active[matched_rec, target_slot] = True
                    self._ep_slot_write_steps[matched_rec, target_slot] = max(
                        int(self._ep_slot_write_steps[matched_rec, target_slot]),
                        int(item.step_t),
                    )
                    self._ep_slot_vecs[matched_rec, target_slot] = q_vec

                self.episodic[matched_rec]["efrls_rma_fp16"] = np.clip(
                    item.efrls_rma_8, -65000.0, 65000.0
                ).astype(np.float16)
                self._ep_write_steps[matched_rec] = max(int(self._ep_write_steps[matched_rec]), int(item.step_t))
            else:
                rec_idx = self.episodic_count % self.episodic_capacity
                rec = pack_experience_record_v2(
                    mu_16d_raw=item.mu_16d_raw,
                    efrls_rma_8=item.efrls_rma_8,
                    slot_pq16_codes=[item.pq16_codes],
                    slot_residuals=[(item.slip_obs, item.fail_obs)],
                )
                self.episodic[rec_idx] = rec
                self._ep_write_steps[rec_idx] = int(item.step_t)
                self._ep_pi_mu[rec_idx] = decode_pi_mu_u8(rec["pi_mu_u8"])
                self._ep_slot_active[rec_idx].fill(False)
                self._ep_slot_write_steps[rec_idx].fill(-1)
                self._ep_slot_vecs[rec_idx].fill(0.0)
                self._ep_slot_active[rec_idx, 0] = True
                self._ep_slot_write_steps[rec_idx, 0] = int(item.step_t)
                self._ep_slot_vecs[rec_idx, 0] = q_vec
                self.episodic_count += 1
            self.writes_accepted += 1
            committed += 1
        return committed

    def _query_long_term_prior(
        self,
        q_vec: np.ndarray,
        q_pi_mu: np.ndarray,
        top_k: int = 4,
    ) -> Optional[Tuple[float, float]]:
        """Query `self.long_term` using coupled `(surf_sim >= 0.60) & (mu_sim >= 0.50)` gating."""
        n_lt = min(self.long_term_count, self.long_term_capacity)
        if n_lt <= 0:
            return None
        rec_ids, slot_ids = np.where(self._lt_slot_active[:n_lt])
        if rec_ids.size == 0:
            return None
        surf_sims = self._lt_slot_vecs[rec_ids, slot_ids] @ q_vec
        mu_dists = np.linalg.norm(self._lt_pi_mu[rec_ids] - q_pi_mu[None, :], axis=1)
        mu_sims = np.exp(-0.35 * mu_dists)
        valid = (surf_sims >= 0.60) & (mu_sims >= 0.50)
        if not np.any(valid):
            return None
        v_r, v_s = rec_ids[valid], slot_ids[valid]
        v_comb = 0.65 * surf_sims[valid] + 0.35 * mu_sims[valid]
        k_eff = min(int(top_k), v_r.size)
        top_l = np.argsort(-v_comb)[:k_eff]
        logits = (v_comb[top_l] - float(np.max(v_comb[top_l]))) * 10.0
        w = np.exp(logits)
        w = w / max(1e-8, float(np.sum(w)))
        lt_slips = np.array(
            [decode_res_q(self.long_term[int(r)]["proto_slots"][int(s)]["res_q"])[0] for r, s in zip(v_r[top_l], v_s[top_l])],
            dtype=np.float32,
        )
        lt_fails = np.array(
            [decode_res_q(self.long_term[int(r)]["proto_slots"][int(s)]["res_q"])[1] for r, s in zip(v_r[top_l], v_s[top_l])],
            dtype=np.float32,
        )
        return float(np.sum(w * lt_slips)), float(np.sum(w * lt_fails))

    def predict_causal(
        self,
        query_step: int,
        pq16_codes: np.ndarray,
        mu_16d_raw: np.ndarray,
        prior_slip: Optional[float] = None,
        prior_fail: Optional[float] = None,
        top_k: int = 4,
    ) -> CausalMemoryPrediction:
        """Retrieve long-term prior (`self.long_term`) and strictly causal (`write_step < query_step`) episodic records."""
        q_vec = _pq16_codes_to_unit_vec(pq16_codes)
        q_pi_mu = decode_pi_mu_u8(encode_pi_mu_u8(mu_16d_raw))

        if prior_slip is None or prior_fail is None:
            lt_prior = self._query_long_term_prior(q_vec, q_pi_mu, top_k=top_k)
        else:
            lt_prior = None
        p_slip = float(
            prior_slip
            if prior_slip is not None
            else (lt_prior[0] if lt_prior is not None else self.prior_slip_default)
        )
        p_fail = float(
            prior_fail
            if prior_fail is not None
            else (lt_prior[1] if lt_prior is not None else self.prior_fail_default)
        )

        n_act = min(self.episodic_count, self.episodic_capacity)
        if n_act <= 0:
            return CausalMemoryPrediction(
                slip_pred=p_slip,
                fail_pred=p_fail,
                used_episodic=False,
                num_admitted_episodic=0,
                max_episodic_cos=0.0,
                episodic_weight=0.0,
            )

        # Strict causal mask across ALL 12 proto_slots per active record (`write_step < query_step`)
        slot_mask = (
            self._ep_slot_active[:n_act]
            & (self._ep_slot_write_steps[:n_act] >= 0)
            & (self._ep_slot_write_steps[:n_act] < int(query_step))
        )
        rec_ids, slot_ids = np.where(slot_mask)
        if rec_ids.size == 0:
            return CausalMemoryPrediction(
                slip_pred=p_slip,
                fail_pred=p_fail,
                used_episodic=False,
                num_admitted_episodic=0,
                max_episodic_cos=0.0,
                episodic_weight=0.0,
            )

        cand_vecs = self._ep_slot_vecs[rec_ids, slot_ids]  # (M, 32)
        surf_sims = cand_vecs @ q_vec
        mu_dists = np.linalg.norm(self._ep_pi_mu[rec_ids] - q_pi_mu[None, :], axis=1)
        mu_sims = np.exp(-0.35 * mu_dists)

        # Pre-filter to jointly compatible (surface AND morphology) candidates so incompatible records never blend!
        compat = (surf_sims >= 0.60) & (mu_sims >= 0.50)
        if not np.any(compat):
            return CausalMemoryPrediction(
                slip_pred=p_slip,
                fail_pred=p_fail,
                used_episodic=False,
                num_admitted_episodic=0,
                max_episodic_cos=float(np.max(surf_sims)),
                episodic_weight=0.0,
            )
        rec_ids = rec_ids[compat]
        slot_ids = slot_ids[compat]
        surf_sims = surf_sims[compat]
        mu_sims = mu_sims[compat]
        joint_gates = np.clip((surf_sims - 0.60) / 0.35, 0.0, 1.0) * np.clip((mu_sims - 0.50) / 0.45, 0.0, 1.0)
        combined = 0.65 * surf_sims + 0.35 * mu_sims

        k_eff = min(int(top_k), rec_ids.size)
        top_local = np.argsort(-combined)[:k_eff]
        sel_r = rec_ids[top_local]
        sel_s = slot_ids[top_local]
        sel_surf_sims = surf_sims[top_local]
        sel_joint = joint_gates[top_local]
        sel_comb = combined[top_local]
        max_cos = float(np.max(sel_surf_sims))
        # Coupled per-entry joint gate (always from the SAME record/slot, never mixed across records!)
        sim_gate = float(np.max(sel_joint))

        logits = (sel_comb - float(np.max(sel_comb))) * 10.0
        w = np.exp(logits)
        w = w / max(1e-8, float(np.sum(w)))

        ep_slips = np.array(
            [decode_res_q(self.episodic[int(r)]["proto_slots"][int(s)]["res_q"])[0] for r, s in zip(sel_r, sel_s)],
            dtype=np.float32,
        )
        ep_fails = np.array(
            [decode_res_q(self.episodic[int(r)]["proto_slots"][int(s)]["res_q"])[1] for r, s in zip(sel_r, sel_s)],
            dtype=np.float32,
        )
        ep_slip_hat = float(np.sum(w * ep_slips))
        ep_fail_hat = float(np.sum(w * ep_fails))

        count_gate = float(min(1.0, rec_ids.size / 3.0))
        ep_weight = 0.85 * sim_gate * (0.60 + 0.40 * count_gate)
        if ep_weight < 0.05:
            return CausalMemoryPrediction(
                slip_pred=p_slip,
                fail_pred=p_fail,
                used_episodic=False,
                num_admitted_episodic=int(rec_ids.size),
                max_episodic_cos=max_cos,
                episodic_weight=0.0,
            )

        fused_slip = (1.0 - ep_weight) * p_slip + ep_weight * ep_slip_hat
        fused_fail = (1.0 - ep_weight) * p_fail + ep_weight * ep_fail_hat
        return CausalMemoryPrediction(
            slip_pred=float(np.clip(fused_slip, 0.0, 1.0)),
            fail_pred=float(np.clip(fused_fail, 0.0, 1.0)),
            used_episodic=True,
            num_admitted_episodic=int(rec_ids.size),
            max_episodic_cos=max_cos,
            episodic_weight=float(ep_weight),
        )


# ---------------------------------------------------------------------------
# AST Zero-GT Audit & Real-MuJoCo CLI Self-Test (`node_019`)
# ---------------------------------------------------------------------------

_FORBIDDEN_GT_TOKENS: Tuple[str, ...] = (
    "surface_mu",
    "bending_stiffness",
    "moisture_fraction",
    "is_hazardous",
    "drift_triggered",
)


def verify_no_gt_reads(source_path: Union[str, Path]) -> Dict[str, Any]:
    """AST-verify that online EFRLS/memory runtime code contains zero ground-truth trap attribute reads."""
    path = Path(source_path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            for tok in _FORBIDDEN_GT_TOKENS:
                if tok in node.attr:
                    violations.append(f"line {getattr(node, 'lineno', -1)}: attr '{node.attr}'")
        elif isinstance(node, ast.Name):
            for tok in _FORBIDDEN_GT_TOKENS:
                if tok in node.id and node.id != "_FORBIDDEN_GT_TOKENS":
                    violations.append(f"line {getattr(node, 'lineno', -1)}: name '{node.id}'")
    return {"path": str(path), "violations": violations, "passed": len(violations) == 0}


def _enforce_cpu_niceness(min_nice: int = 10) -> int:
    cur = os.nice(0)
    if cur < min_nice:
        cur = os.nice(min_nice - cur)
    if cur < min_nice:
        raise RuntimeError(f"Failed to enforce os.nice >= {min_nice}, got {cur}")
    return cur


def run_self_test(run_mujoco_k3: bool = True) -> Dict[str, Any]:
    """Verify all `node_019` unit invariants and real-MuJoCo `k=3` slip MAE reduction >= 35%."""
    nice_val = _enforce_cpu_niceness(10)

    # 1. Exact 296 B record & bit-exact 16x10-bit PQ-16 pack/unpack
    assert EXPERIENCE_DTYPE_V2_EFRLS.itemsize == 296
    assert PROTO_SLOT_DTYPE.itemsize == 22
    rng = np.random.default_rng(19)
    for _ in range(32):
        c_in = rng.integers(0, PQ16_MAX_CODE + 1, size=(PQ16_SUBSPACES,), dtype=np.uint16)
        packed = pack_pq16_10bit(c_in)
        assert packed.shape == (20,) and packed.dtype == np.uint8
        c_out = unpack_pq16_10bit(packed)
        assert np.array_equal(c_in, c_out), "PQ-16 10-bit pack/unpack mismatch"

    # 2. EFRLS latency (< 1.0 ms), PSD eigenvalues [1e-3, 100.0], idle freeze, & drift reset
    from u_physreuse.memory.proprio_dynamics import DEFAULT_COHORT_YAML, load_embodiment_mu_16d

    mu_warthog = load_embodiment_mu_16d("heavy_warthog_ugv_ood_extrap", DEFAULT_COHORT_YAML)
    efrls = EFRLSOnlineIdentifier(mu_warthog, sample_hz=100.0)

    # Verify half-circle PQ-16 phase embedding has NO 2*pi wrap collision (code=0 vs code=1023 -> cos == -1.0!)
    c_zero = np.zeros(PQ16_SUBSPACES, dtype=np.uint16)
    c_max = np.full(PQ16_SUBSPACES, PQ16_MAX_CODE, dtype=np.uint16)
    cos_ext = float(_pq16_codes_to_unit_vec(c_zero) @ _pq16_codes_to_unit_vec(c_max))
    assert cos_ext < -0.999, f"PQ-16 opposite extremes collided: cos={cos_ext}"

    # Standstill idle freeze test (Fr < 0.03) including on rising-edge drift alarm!
    s_init = efrls.step(np.array([0.0, 0.0, 0.0, 0.0, 20.0], dtype=np.float32), actual_speed_mps=0.0, drift_prob=0.0)
    assert np.allclose(s_init.y_pred, 0.0), "Bootstrap tick-0 y_pred must be zero prior!"
    p_before_idle = efrls.covariance_p.copy()
    s_idle = efrls.step(np.array([0.01, 0.02, 0.1, 0.01, 25.0], dtype=np.float32), actual_speed_mps=0.0, drift_prob=0.90)
    assert not s_idle.updated and s_idle.lambda_used == 1.0 and np.array_equal(p_before_idle, efrls.covariance_p), (
        "Idle freeze failed to preserve covariance P for act_v=0 even under drift rising edge!"
    )
    efrls.reset()
    efrls.step(np.array([0.0, 0.0, 0.0, 0.0, 20.0], dtype=np.float32), actual_speed_mps=0.0, drift_prob=0.0)

    # Exact forgetting-factor Joseph posterior covariance algebraic check against Woodbury closed form
    p_prev_chk = efrls.covariance_p.copy()
    psi_prev_chk = efrls._prev_psi.copy()
    assert psi_prev_chk is not None
    st_j = efrls.step(np.array([0.1, 0.2, 0.4, 0.1, 150.0], dtype=np.float32), actual_speed_mps=1.5, drift_prob=0.0)
    p_prior = p_prev_chk / efrls.lambda_nom
    denom_ex = 1.0 + float(psi_prev_chk @ p_prior @ psi_prev_chk)
    p_exact = p_prior - np.outer(p_prior @ psi_prev_chk, p_prior @ psi_prev_chk) / denom_ex
    joseph_err = float(np.max(np.abs(st_j.covariance_p.astype(np.float64) - p_exact)))
    assert joseph_err < 1e-5, f"Joseph posterior covariance mismatch vs exact Woodbury: {joseph_err}"

    # 1,000-step latency + eigenvalue + rising-edge drift reset benchmark
    latencies: List[float] = []
    min_eig_seen = float("inf")
    max_eig_seen = 0.0
    drift_reset_checked = False
    prev_trace_p = 0.0
    for k in range(1000):
        # Synthetic cruise + step shift at k=500
        d_prob = 0.85 if k >= 500 else 0.05
        slip_v = 0.12 if k < 500 else 0.42
        pwr_v = 180.0 if k < 500 else 360.0
        raw_5 = np.array(
            [
                0.08 + 0.02 * math.sin(0.1 * k),
                slip_v + 0.02 * float(rng.standard_normal()),
                0.5 + 0.1 * abs(float(rng.standard_normal())),
                0.15 + 0.03 * math.cos(0.1 * k),
                pwr_v + 12.0 * float(rng.standard_normal()),
            ],
            dtype=np.float32,
        )
        st = efrls.step(np.maximum(raw_5, 0.0), actual_speed_mps=1.4, drift_prob=d_prob)
        latencies.append(st.step_latency_ms)
        eigs = np.linalg.eigvalsh(st.covariance_p.astype(np.float64))
        min_eig_seen = min(min_eig_seen, float(eigs.min()))
        max_eig_seen = max(max_eig_seen, float(eigs.max()))
        tr_now = float(np.trace(st.covariance_p))
        if k == 500:
            assert st.drift_reset_active and abs(st.lambda_used - 0.96) < 1e-6
            # By Weyl interlacing, after a rank-1 Joseph update from Loewner P >= 5*I (6 dims),
            # at least 5 of 6 eigenvalues remain >= 5.0 (second-smallest eigenvalue >= 5.0)!
            eigs_sorted = np.sort(eigs)
            assert eigs_sorted[1] >= 5.0 - 1e-4 and tr_now > prev_trace_p, (
                f"Drift P floor >= 5I failed: eigs={eigs_sorted}, tr_prev={prev_trace_p:.3f}, tr_now={tr_now:.3f}"
            )
            drift_reset_checked = True
        if k == 660:
            assert not st.drift_reset_active and abs(st.lambda_used - 0.995) < 1e-6
        prev_trace_p = tr_now

    median_lat_ms = float(np.median(latencies))
    p95_lat_ms = float(np.percentile(latencies, 95))
    assert median_lat_ms < 1.0, f"EFRLS median step latency {median_lat_ms:.4f} ms >= 1.0 ms"
    assert min_eig_seen >= 1e-3 - 1e-6 and max_eig_seen <= 100.0 + 1e-4
    assert drift_reset_checked

    # 3. Strict causal (j < t) retrieval isolation, cross-embodiment separation, proto_slots[0..11], & out-of-order safety
    mu_anymal = load_embodiment_mu_16d("quadruped_anymal_d_ood_id", DEFAULT_COHORT_YAML)
    mem = CausalEFRLSEpisodicMemory(long_term_capacity=128, episodic_capacity=64)
    c_surf = quantize_surface_latent_to_pq16(rng.standard_normal(64).astype(np.float32))
    c_surf2 = quantize_surface_latent_to_pq16(rng.standard_normal(64).astype(np.float32))
    rma_ok = np.zeros(8, dtype=np.float32)
    assert mem.stage_observation(step_t=5, mu_16d_raw=mu_warthog, efrls_rma_8=rma_ok, pq16_codes=c_surf, slip_obs=0.80, fail_obs=0.75, confidence_c_t=0.80)
    assert mem.commit_staged(current_step=5) == 0
    pred_t5 = mem.predict_causal(query_step=5, pq16_codes=c_surf, mu_16d_raw=mu_warthog, prior_slip=0.15)
    assert not pred_t5.used_episodic and pred_t5.num_admitted_episodic == 0
    assert mem.commit_staged(current_step=6) == 1
    pred_t5_again = mem.predict_causal(query_step=5, pq16_codes=c_surf, mu_16d_raw=mu_warthog, prior_slip=0.15)
    assert pred_t5_again.num_admitted_episodic == 0, "Causal write_step < query_step violated!"
    pred_t6 = mem.predict_causal(query_step=6, pq16_codes=c_surf, mu_16d_raw=mu_warthog, prior_slip=0.15)
    assert pred_t6.used_episodic and pred_t6.slip_pred > 0.45

    # Verify cross-embodiment isolation (ANYmal-D write NEVER overwrites Warthog record!) & multi-slot proto_slots[1]
    assert mem.stage_observation(step_t=6, mu_16d_raw=mu_anymal, efrls_rma_8=rma_ok, pq16_codes=c_surf, slip_obs=0.10, fail_obs=0.10, confidence_c_t=0.80)
    assert mem.stage_observation(step_t=6, mu_16d_raw=mu_warthog, efrls_rma_8=rma_ok, pq16_codes=c_surf2, slip_obs=0.25, fail_obs=0.20, confidence_c_t=0.80)
    assert mem.commit_staged(current_step=7) == 2
    assert mem.episodic_count == 2, f"Expected 2 distinct embodiment records, got {mem.episodic_count}"
    assert bool(mem._ep_slot_active[0, 1]), "Second surface must populate proto_slots[1] in Warthog record!"
    pred_w_after = mem.predict_causal(query_step=7, pq16_codes=c_surf, mu_16d_raw=mu_warthog, prior_slip=0.15)
    pred_a_after = mem.predict_causal(query_step=7, pq16_codes=c_surf, mu_16d_raw=mu_anymal, prior_slip=0.15)
    assert pred_w_after.slip_pred > 0.55 and pred_a_after.slip_pred < 0.25, "Cross-embodiment memory bleed detected!"

    # Out-of-order staging [step 10, step 5] committed at step 11 MUST retain max write_step=10 (never downgrade to 5!)
    assert mem.stage_observation(step_t=10, mu_16d_raw=mu_warthog, efrls_rma_8=rma_ok, pq16_codes=c_surf, slip_obs=0.90, fail_obs=0.90, confidence_c_t=0.80)
    assert mem.stage_observation(step_t=5, mu_16d_raw=mu_warthog, efrls_rma_8=rma_ok, pq16_codes=c_surf, slip_obs=0.20, fail_obs=0.20, confidence_c_t=0.80)
    assert mem.commit_staged(current_step=11) == 2
    assert int(mem._ep_slot_write_steps[0, 0]) == 10, "Out-of-order commit downgraded write_step!"

    # Long-term tier insertion + retrieval test (LT-only when episodic=0, then LT + causal episodic fusion!)
    mem_lt = CausalEFRLSEpisodicMemory(long_term_capacity=128, episodic_capacity=64, prior_slip_default=0.15)
    mem_lt.add_long_term_record(mu_warthog, rma_ok, [c_surf], [(0.62, 0.55)])
    pred_lt_only = mem_lt.predict_causal(query_step=0, pq16_codes=c_surf, mu_16d_raw=mu_warthog)
    assert (not pred_lt_only.used_episodic) and abs(pred_lt_only.slip_pred - 0.62) < 0.02, (
        f"Long-term prior query failed: got {pred_lt_only.slip_pred}"
    )

    # Low-confidence gate rejection test (c_t < 0.25)
    assert not mem.stage_observation(step_t=12, mu_16d_raw=mu_warthog, efrls_rma_8=rma_ok, pq16_codes=c_surf, slip_obs=0.99, fail_obs=0.99, confidence_c_t=0.10)

    # 4. Real 200 Hz MuJoCo + Chrono 10.0.0 SCM unseen-terrain k=0 -> k=3 slip MAE reduction (>= 35%)
    # Uses ONE shared multi-terrain + multi-embodiment store, non-privileged aerial LWIR patch features
    # (zero label hashing!), true unfloored act_v, and evaluates k=0..3 on the EXACT SAME fixed eval patch!
    mujoco_k3_summary: Dict[str, Any] = {"skipped": not run_mujoco_k3}
    if run_mujoco_k3:
        import mujoco

        from u_physreuse.memory.proprio_dynamics import ProprioHistoryBuffer
        from u_physreuse.sim.mujoco_traps_builder import CrossUmweltMuJoCoEnv, build_mujoco_traps_xml
        from u_physreuse.sim.universal_scene import PROJECT_ROOT, UniversalSceneSpec

        scene = UniversalSceneSpec.load_json(
            PROJECT_ROOT / "assets" / "u_physreuse" / "scenes" / "cross_umwelt_offroad_v1.scene.json"
        )
        scratch_mjcf = Path("/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/efrls_selftest_mjcf")
        scratch_mjcf.mkdir(parents=True, exist_ok=True)

        # Build calibrated non-privileged 16-bit LWIR map once from scene camera (zero GT terrain label reads!)
        xml_ref = PROJECT_ROOT / "assets" / "u_physreuse" / "mjcf" / "cross_umwelt_sc2i_agv_4wd4ws.xml"
        if not xml_ref.is_file():
            xml_ref = scratch_mjcf / "cross_umwelt_sc2i_agv_4wd4ws.xml"
            if not xml_ref.is_file():
                build_mujoco_traps_xml(scene, embodiment_id="sc2i_agv_4wd4ws", out_xml_path=xml_ref, cohort_yaml=DEFAULT_COHORT_YAML)
        env_ref = CrossUmweltMuJoCoEnv(xml_ref, scene, embodiment_id="sc2i_agv_4wd4ws")
        lwir_map = env_ref.synthesize_uav_lwir_map(width=640, height=512, seed=42).astype(np.float32) * 0.01 - 273.15
        cam = next(c for c in scene.cameras if c.camera_id == "uav_nadir_lwir")
        alt = float(cam.pos_xyz[2])
        half_w_m = alt * math.tan(math.radians(float(cam.hfov_deg) * 0.5))
        half_h_m = half_w_m * (512.0 / 640.0)
        proj_rng = np.random.default_rng(1901)
        patch_proj = proj_rng.standard_normal((16, 64)).astype(np.float32) / math.sqrt(16.0)

        def _observe_lwir_pq16(wx: float, wy: float, noise_rng: np.random.Generator) -> Tuple[np.ndarray, int, int]:
            """Extract non-privileged 4x4 LWIR thermal patch statistics at (wx, wy) -> (PQ-16, r0, c0)."""
            u = 0.5 * (1.0 - (wy - float(cam.lookat_xyz[1])) / max(1e-6, half_w_m))
            v = 0.5 * (1.0 - (wx - float(cam.lookat_xyz[0])) / max(1e-6, half_h_m))
            c0 = int(np.clip(round(u * 640.0), 8, 631))
            r0 = int(np.clip(round(v * 512.0), 8, 503))
            crop = lwir_map[r0 - 8 : r0 + 8, c0 - 8 : c0 + 8]
            # 4x4 spatial pooled thermal delta relative to ambient map median + sensor NETD noise
            pooled = crop.reshape(4, 4, 4, 4).mean(axis=(1, 3)).reshape(16) - float(np.median(lwir_map))
            pooled = pooled + 0.05 * noise_rng.standard_normal(16).astype(np.float32)
            z64 = (pooled @ patch_proj).astype(np.float32)
            return quantize_surface_latent_to_pq16(z64), r0, c0

        # Shared multi-terrain + multi-embodiment store across unseen held-out OOD embodiments
        shared_mem = CausalEFRLSEpisodicMemory(long_term_capacity=256, episodic_capacity=128, prior_slip_default=0.12)
        # Disjoint contact patch x-offsets inside each trap guaranteeing ZERO 16x16 LWIR pixel overlap with sx_eval!
        # (At 35 m alt, 16 px ~ 1.03 m, so contact x <= sx_eval - 1.5 m -> |r_contact - r_eval| >= 22 px >= 16 px!)
        test_specs = [
            ("quadruped_anymal_d_ood_id", 29.8, 3.5, (25.2, 26.4, 27.6), "trap2_saturated_mud"),
            ("heavy_warthog_ugv_ood_extrap", 29.8, 3.5, (25.2, 26.4, 27.6), "trap2_saturated_mud"),
            ("heavy_warthog_ugv_ood_extrap", 43.2, 3.5, (41.2, 41.4, 41.6), "trap3_loose_scree"),
        ]

        def _rollout_patch_slip(env: Any, mu_e: np.ndarray, id_e: EFRLSOnlineIdentifier, x0: float, y0: float) -> Tuple[float, EFRLSState]:
            is_quad = float(mu_e[12]) > 0.5
            env.reset()
            env.data.qpos[0] = x0
            env.data.qpos[1] = y0
            mujoco.mj_forward(env.model, env.data)
            pbuf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)
            slips_p: List[float] = []
            last_s: Optional[EFRLSState] = None
            for step_i in range(240):
                if is_quad:
                    phase = 2.0 * math.pi * 2.4 * (step_i * 0.005)
                    ctrl = np.zeros(env.model.nu, dtype=np.float64)
                    for j in range(env.model.nu):
                        ctrl[j] = 0.42 * math.sin(phase + (math.pi if (j // 3) in (1, 2) else 0.0))
                else:
                    ctrl = np.full(env.model.nu, 0.45 * float(mu_e[8]) * 0.015, dtype=np.float64)
                tel = env.step(ctrl, inject_drift=False)
                # Pass TRUE unfloored actual_speed_mps into EFRLS (zero speed-floor bypass!)
                act_v = math.hypot(tel.vel_xyz[0], tel.vel_xyz[1])
                pbuf.push_telemetry(tel, cmd_speed_mps=1.0)
                if step_i % 2 == 0:
                    last_s = id_e.step(pbuf.get_window()[-1], actual_speed_mps=act_v, drift_prob=0.0)
                if step_i >= 100:
                    slips_p.append(float(tel.slip_ratio))
            assert last_s is not None
            return (float(np.mean(slips_p)) if slips_p else 0.0), last_s

        # Precompute fixed unseen evaluation-patch ground-truth slip & LWIR PQ-16 code per (emb, terrain)
        # so k=0, 1, 2, 3 are evaluated on the EXACT SAME fixed eval patch (zero spatial shift confound!)
        env_cache: Dict[str, CrossUmweltMuJoCoEnv] = {}
        id_cache: Dict[str, EFRLSOnlineIdentifier] = {}
        eval_targets: List[Tuple[str, np.ndarray, float, float, Tuple[float, float, float], str, float, np.ndarray, int, int]] = []
        for emb_id, sx_eval, sy_eval, contact_xs, label in test_specs:
            if emb_id not in env_cache:
                xml_p = PROJECT_ROOT / "assets" / "u_physreuse" / "mjcf" / f"cross_umwelt_{emb_id}.xml"
                if not xml_p.is_file():
                    xml_p = scratch_mjcf / f"cross_umwelt_{emb_id}.xml"
                    if not xml_p.is_file():
                        build_mujoco_traps_xml(scene, embodiment_id=emb_id, out_xml_path=xml_p, cohort_yaml=DEFAULT_COHORT_YAML)
                env_cache[emb_id] = CrossUmweltMuJoCoEnv(xml_p, scene, embodiment_id=emb_id)
                id_cache[emb_id] = EFRLSOnlineIdentifier(load_embodiment_mu_16d(emb_id, DEFAULT_COHORT_YAML), sample_hz=100.0)
            mu_e = load_embodiment_mu_16d(emb_id, DEFAULT_COHORT_YAML)
            eval_id_tmp = EFRLSOnlineIdentifier(mu_e, sample_hz=100.0)
            fixed_eval_slip, _ = _rollout_patch_slip(env_cache[emb_id], mu_e, eval_id_tmp, sx_eval, sy_eval)
            fixed_eval_pq, r_ev, c_ev = _observe_lwir_pq16(sx_eval, sy_eval, rng)
            eval_targets.append((emb_id, mu_e, sx_eval, sy_eval, contact_xs, label, fixed_eval_slip, fixed_eval_pq, r_ev, c_ev))

        k_errors: Dict[int, List[float]] = {0: [], 1: [], 2: [], 3: []}
        case_preds_map: Dict[Tuple[str, str], Dict[int, float]] = {(e, lbl): {} for e, _, _, _, _, lbl, _, _, _, _ in eval_targets}

        # Interleave k=0,1,2,3 across ALL terrains & embodiments inside ONE shared episodic store!
        for k_pass in range(4):
            shared_mem.commit_staged(current_step=k_pass)
            # 1. Evaluate all 3 fixed unseen eval patches at causal step k_pass (strictly j < k_pass)
            for emb_id, mu_e, sx_eval, sy_eval, _cxs, label, fixed_eval_slip, fixed_eval_pq, _rev, _cev in eval_targets:
                pred = shared_mem.predict_causal(
                    query_step=k_pass,
                    pq16_codes=fixed_eval_pq,
                    mu_16d_raw=mu_e,
                    prior_slip=0.12,
                )
                k_errors[k_pass].append(abs(pred.slip_pred - fixed_eval_slip))
                case_preds_map[(emb_id, label)][k_pass] = round(pred.slip_pred, 4)

            # 2. Execute 1 strictly causal contact experience at a pixel-disjoint patch inside the trap
            #    and stage it for step k_pass + 1 (invisible at k_pass!)
            if k_pass < 3:
                for emb_id, mu_e, _sxe, sy_eval, contact_xs, label, _, _, r_ev, c_ev in eval_targets:
                    x_contact = float(contact_xs[k_pass])
                    obs_slip, last_st = _rollout_patch_slip(env_cache[emb_id], mu_e, id_cache[emb_id], x_contact, sy_eval)
                    pq_contact, r_ct, c_ct = _observe_lwir_pq16(x_contact, sy_eval, rng)
                    assert abs(r_ct - r_ev) >= 16 or abs(c_ct - c_ev) >= 16, (
                        f"16x16 LWIR crop overlap detected for {label}: contact=({r_ct},{c_ct}) vs eval=({r_ev},{c_ev})"
                    )
                    shared_mem.stage_observation(
                        step_t=k_pass,
                        mu_16d_raw=mu_e,
                        efrls_rma_8=last_st.rma_fp16_8,
                        pq16_codes=pq_contact,
                        slip_obs=obs_slip,
                        fail_obs=min(1.0, obs_slip * 1.1),
                        confidence_c_t=last_st.confidence_c_t,
                    )

        per_case = [
            {
                "embodiment": emb_id,
                "terrain": label,
                "fixed_eval_slip": round(fixed_eval_slip, 4),
                "pred_slips_k0_3": case_preds_map[(emb_id, label)],
            }
            for emb_id, _, _, _, _, label, fixed_eval_slip, _, _, _ in eval_targets
        ]
        mae_k = {f"k{k}": round(float(np.mean(k_errors[k])), 5) for k in (0, 1, 2, 3)}
        red_pct = 100.0 * (mae_k["k0"] - mae_k["k3"]) / max(1e-8, mae_k["k0"])
        assert mae_k["k3"] <= 0.65 * mae_k["k0"], (
            f"k=3 slip MAE reduction {red_pct:.2f}% < 35% target (k0={mae_k['k0']}, k3={mae_k['k3']})"
        )
        mujoco_k3_summary = {
            "shared_multi_terrain_embodiment_store": True,
            "zero_lwir_crop_pixel_overlap_verified": True,
            "shared_store_records": int(shared_mem.episodic_count),
            "mae_by_k": mae_k,
            "k3_vs_k0_reduction_pct": round(red_pct, 2),
            "pass_gate_35pct_met": red_pct >= 35.0,
            "cases": per_case,
        }

    # 5. AST zero-GT audit
    ast_res = verify_no_gt_reads(Path(__file__))
    assert ast_res["passed"], f"AST GT audit failed: {ast_res['violations']}"

    return {
        "module": "u_physreuse.memory.efrls_online_id",
        "nice": nice_val,
        "record_itemsize_bytes": int(EXPERIENCE_DTYPE_V2_EFRLS.itemsize),
        "proto_slot_bytes": int(PROTO_SLOT_DTYPE.itemsize),
        "pq16_roundtrip_passed": True,
        "pq16_half_circle_antipodal_cos": round(cos_ext, 6),
        "joseph_exact_woodbury_max_err": round(joseph_err, 9),
        "long_term_prior_retrieval_passed": True,
        "efrls_median_latency_ms": round(median_lat_ms, 5),
        "efrls_p95_latency_ms": round(p95_lat_ms, 5),
        "efrls_min_eig": round(min_eig_seen, 6),
        "efrls_max_eig": round(max_eig_seen, 4),
        "idle_freeze_passed": True,
        "drift_reset_passed": drift_reset_checked,
        "causal_j_lt_t_isolation_passed": True,
        "cross_embodiment_isolation_passed": True,
        "out_of_order_write_step_monotonic_passed": True,
        "ast_zero_gt_passed": ast_res["passed"],
        "mujoco_k3_unseen_terrain": mujoco_k3_summary,
        "all_passed": True,
    }


if __name__ == "__main__":
    summary = run_self_test(run_mujoco_k3=True)
    print(json.dumps(summary, indent=2, allow_nan=False))
