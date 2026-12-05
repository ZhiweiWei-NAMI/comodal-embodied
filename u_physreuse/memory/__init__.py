"""Module 3: Online proprioceptive dynamics encoder & cross-embodiment experience memory.

Supports two explicit binary FP16 schemas:
  1. Legacy outcome-only schema (`EXPERIENCE_DTYPE`, 296 bytes/record):
       z_phys (96) + mu (16) + phi_hat (32) + y_phys (4) = 148 FP16 = 296 B.
  2. Action-conditioned schema (`ACTION_CONDITIONED_EXPERIENCE_DTYPE`, 304 bytes/record):
       z_phys (96) + mu (16) + phi_hat (32) + action_summary (4) + y_phys (4) = 152 FP16 = 304 B,
     where `action_summary = [v_exec_mps, yaw_rate_rps, duration_s, gait_or_drive_mode]` enables
     modeling `p_hat(y | z_phys, mu, phi_hat, a)` across slow straight vs fast turning contacts.
"""

from typing import Optional
import numpy as np

ACTION_SUMMARY_DIM: int = 4  # [v_exec_mps, yaw_rate_rps, duration_s, gait_or_drive_mode]

# Exact 296-byte FP16 legacy tuple layout (backward-compatible with Stage 1-2 saved .npz stores):
# z_phys (96) + mu (16) + phi_hat (32) + y_phys (4) = 148 float16 values = 296 bytes
EXPERIENCE_DTYPE = np.dtype([
    ("z_phys", np.float16, (96,)),
    ("mu", np.float16, (16,)),
    ("phi_hat", np.float16, (32,)),
    ("y_phys", np.float16, (4,)),  # [slip, M_z, M_p, I_fail]
])
assert EXPERIENCE_DTYPE.itemsize == 296, f"Expected 296B record, got {EXPERIENCE_DTYPE.itemsize}B"

# Action-conditioned 304-byte FP16 tuple layout (+8 bytes for 4-D executed action summary):
ACTION_CONDITIONED_EXPERIENCE_DTYPE = np.dtype([
    ("z_phys", np.float16, (96,)),
    ("mu", np.float16, (16,)),
    ("phi_hat", np.float16, (32,)),
    ("action_summary", np.float16, (ACTION_SUMMARY_DIM,)),  # [v_exec_mps, yaw_rate_rps, duration_s, mode]
    ("y_phys", np.float16, (4,)),  # [slip, M_z, M_p, I_fail]
])
assert ACTION_CONDITIONED_EXPERIENCE_DTYPE.itemsize == 304, (
    f"Expected 304B action-conditioned record, got {ACTION_CONDITIONED_EXPERIENCE_DTYPE.itemsize}B"
)


def upgrade_legacy_records_to_action_conditioned(
    records: np.ndarray,
    default_action_summary: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Losslessly upgrade 296 B `EXPERIENCE_DTYPE` records into 304 B `ACTION_CONDITIONED_EXPERIENCE_DTYPE`."""
    recs = np.asarray(records)
    if recs.dtype == ACTION_CONDITIONED_EXPERIENCE_DTYPE:
        return recs.copy()
    if recs.dtype != EXPERIENCE_DTYPE:
        raise ValueError(f"Unsupported record dtype for upgrade: {recs.dtype}")
    out = np.zeros(recs.shape, dtype=ACTION_CONDITIONED_EXPERIENCE_DTYPE)
    if recs.size > 0:
        out["z_phys"] = recs["z_phys"]
        out["mu"] = recs["mu"]
        out["phi_hat"] = recs["phi_hat"]
        out["y_phys"] = recs["y_phys"]
        if default_action_summary is not None:
            act_fp16 = np.asarray(default_action_summary, dtype=np.float16)
            out["action_summary"] = act_fp16
    return out


class CrossEmbodimentMemory:
    """Dual-tier (long-term shared + local episodic) FP16 physical experience memory (296 B legacy or 304 B action-conditioned)."""

    def __init__(
        self,
        long_term_capacity: int = 50_000,
        episodic_capacity: int = 5_000,
        action_conditioned: bool = False,
    ) -> None:
        self.action_conditioned = bool(action_conditioned)
        self.record_dtype = ACTION_CONDITIONED_EXPERIENCE_DTYPE if self.action_conditioned else EXPERIENCE_DTYPE
        self.schema_version = "v2_action_conditioned_304b" if self.action_conditioned else "v1_outcome_only_296b"
        self.long_term = np.zeros(long_term_capacity, dtype=self.record_dtype)
        self.episodic = np.zeros(episodic_capacity, dtype=self.record_dtype)
        self.long_term_count = 0
        self.episodic_count = 0

    def memory_footprint_mb(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "action_conditioned": self.action_conditioned,
            "record_bytes": int(self.record_dtype.itemsize),
            "long_term_mb": round(self.long_term.nbytes / (1024 * 1024), 2),
            "episodic_mb": round(self.episodic.nbytes / (1024 * 1024), 2),
        }

    def add_episodic(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        action_summary: Optional[np.ndarray] = None,
    ) -> None:
        idx = self.episodic_count % len(self.episodic)
        was_writeable = bool(self.episodic.flags.writeable)
        if not was_writeable:
            self.episodic.flags.writeable = True
        try:
            self.episodic[idx]["z_phys"] = np.asarray(z_phys, dtype=np.float16)
            self.episodic[idx]["mu"] = np.asarray(mu, dtype=np.float16)
            self.episodic[idx]["phi_hat"] = np.asarray(phi_hat, dtype=np.float16)
            if self.action_conditioned:
                act = (
                    np.zeros(ACTION_SUMMARY_DIM, dtype=np.float16)
                    if action_summary is None
                    else np.asarray(action_summary, dtype=np.float16).reshape(ACTION_SUMMARY_DIM)
                )
                self.episodic[idx]["action_summary"] = act
            self.episodic[idx]["y_phys"] = np.asarray(y_phys, dtype=np.float16)
        finally:
            if not was_writeable:
                self.episodic.flags.writeable = False
        self.episodic_count += 1
        self._ep_version = int(getattr(self, "_ep_version", 0)) + 1
