"""Module 3B: Cross-embodiment 296-byte FP16 memory retrieval & morphology-dynamics transfer head.

Wraps & extends `CrossEmbodimentMemory` (`u_physreuse.memory`, 296 bytes/record FP16:
50,000 long-term = 14.11 MB + 5,000 episodic = 1.41 MB) with:
  - Millisecond Top-k physical similarity retrieval over 50k records (`< 5 ms`),
  - `MorphologyTransferHead` (`g_omega(z_phys_far, {e_j}, mu_B, phi_hat) -> (y_hat_phys, sigma_unc)`),
  - High-weight local episodic residual recalibration when same-surface recent contacts exist,
  - Epistemic uncertainty `sigma_unc` for downstream confidence-gated flow-matching guidance.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from u_physreuse.memory import (
    ACTION_CONDITIONED_EXPERIENCE_DTYPE,
    ACTION_SUMMARY_DIM,
    CrossEmbodimentMemory,
    EXPERIENCE_DTYPE,
    upgrade_legacy_records_to_action_conditioned,
)
from u_physreuse.memory.proprio_dynamics import normalize_mu_16d

_FP16_MAX: float = float(np.finfo(np.float16).max)  # 65504.0
_FALLBACK_Y_PHYS: Tuple[float, float, float, float] = (0.5, 1.0, 100.0, 0.5)
_FALLBACK_SIGMA_UNC: float = 1.0


@dataclass
class RetrievalResult:
    """Retrieved Top-k records from long-term & episodic memory tiers."""

    lt_indices: np.ndarray
    lt_sims: np.ndarray
    lt_records: np.ndarray  # structured EXPERIENCE_DTYPE
    ep_indices: np.ndarray
    ep_sims: np.ndarray
    ep_records: np.ndarray  # structured EXPERIENCE_DTYPE
    query_latency_ms: float


@dataclass
class RiskPrediction:
    """Predicted continuous physical outcomes & epistemic uncertainty for embodiment `B`."""

    y_hat_phys: np.ndarray  # [slip, M_z, M_p, fail_prob], shape (4,)
    sigma_unc: float
    episodic_recalibrated: bool
    episodic_weight_used: float
    max_surface_sim: float
    query_latency_ms: float


class CrossEmbodimentExperienceStore:
    """Extends `CrossEmbodimentMemory` with validated atomic writes, read-only key storage, and <5 ms Top-k search."""

    def __init__(
        self,
        memory: Optional[CrossEmbodimentMemory] = None,
        long_term_capacity: int = 50_000,
        episodic_capacity: int = 5_000,
        action_conditioned: bool = False,
    ) -> None:
        injected = memory is not None
        self.memory = memory or CrossEmbodimentMemory(
            long_term_capacity=long_term_capacity,
            episodic_capacity=episodic_capacity,
            action_conditioned=action_conditioned,
        )
        assert EXPERIENCE_DTYPE.itemsize == 296
        assert ACTION_CONDITIONED_EXPERIENCE_DTYPE.itemsize == 304
        valid_dtypes = (EXPERIENCE_DTYPE, ACTION_CONDITIONED_EXPERIENCE_DTYPE)
        if (
            self.memory.long_term.dtype not in valid_dtypes
            or self.memory.episodic.dtype != self.memory.long_term.dtype
        ):
            raise ValueError(
                "Memory tier arrays must both use EXPERIENCE_DTYPE (296 B) or ACTION_CONDITIONED_EXPERIENCE_DTYPE (304 B)"
            )
        self.record_dtype = self.memory.long_term.dtype
        self.action_conditioned = bool(self.record_dtype == ACTION_CONDITIONED_EXPERIENCE_DTYPE)
        if len(self.memory.long_term) <= 0 or len(self.memory.episodic) <= 0:
            raise ValueError("Memory tier capacities must be positive")
        if self.memory.long_term_count < 0 or self.memory.episodic_count < 0:
            raise ValueError("Memory tier counts must be non-negative")

        # Validate all prepopulated active records before adopting injected memory
        self._validate_active_tier(self.memory.long_term, self.active_long_term_count, "long_term")
        self._validate_active_tier(self.memory.episodic, self.active_episodic_count, "episodic")

        # Adopt backing arrays into freshly owned read-only buffers if external callers could
        # hold pre-existing writable views, and store per-tier mutation versions ON `self.memory`
        # so multiple stores wrapping the same `CrossEmbodimentMemory` stay cache-coherent.
        if (
            injected
            and (
                getattr(self.memory, "_store_owned_lt_id", None) != id(self.memory.long_term)
                or self.memory.long_term.flags.writeable
            )
        ):
            lt_owned = np.array(self.memory.long_term, dtype=self.record_dtype, copy=True)
            lt_owned.flags.writeable = False
            self.memory.long_term = lt_owned
            self.memory._store_owned_lt_id = id(lt_owned)
            self.memory._lt_version = int(getattr(self.memory, "_lt_version", 0)) + 1
        else:
            self.memory.long_term.flags.writeable = False
            self.memory._store_owned_lt_id = id(self.memory.long_term)
            if not hasattr(self.memory, "_lt_version"):
                self.memory._lt_version = 0

        if (
            injected
            and (
                getattr(self.memory, "_store_owned_ep_id", None) != id(self.memory.episodic)
                or self.memory.episodic.flags.writeable
            )
        ):
            ep_owned = np.array(self.memory.episodic, dtype=self.record_dtype, copy=True)
            ep_owned.flags.writeable = False
            self.memory.episodic = ep_owned
            self.memory._store_owned_ep_id = id(ep_owned)
            self.memory._ep_version = int(getattr(self.memory, "_ep_version", 0)) + 1
        else:
            self.memory.episodic.flags.writeable = False
            self.memory._store_owned_ep_id = id(self.memory.episodic)
            if not hasattr(self.memory, "_ep_version"):
                self.memory._ep_version = 0

        # Cached L2-normalized FP32 lookup matrices for sub-2 ms BLAS similarity search
        self._lt_norm_cache: Optional[np.ndarray] = None
        self._lt_cache_state: Optional[Tuple[int, int, int]] = None
        self._ep_norm_cache: Optional[np.ndarray] = None
        self._ep_cache_state: Optional[Tuple[int, int, int]] = None

    @staticmethod
    def _validate_active_tier(backing: np.ndarray, active_count: int, tier_name: str) -> None:
        if active_count <= 0:
            return
        active = backing[:active_count]
        fields = (
            ("z_phys", "mu", "phi_hat", "action_summary", "y_phys")
            if "action_summary" in (backing.dtype.names or ())
            else ("z_phys", "mu", "phi_hat", "y_phys")
        )
        for field_name in fields:
            vals = active[field_name]
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Injected {tier_name} tier contains non-finite values in '{field_name}'")

    @property
    def active_long_term_count(self) -> int:
        return min(self.memory.long_term_count, len(self.memory.long_term))

    @property
    def active_episodic_count(self) -> int:
        return min(self.memory.episodic_count, len(self.memory.episodic))

    @property
    def long_term_version(self) -> int:
        return int(getattr(self.memory, "_lt_version", 0))

    @property
    def episodic_version(self) -> int:
        return int(getattr(self.memory, "_ep_version", 0))

    def memory_footprint_mb(self) -> dict:
        base = dict(self.memory.memory_footprint_mb())
        lt_record_bytes = int(self.memory.long_term.nbytes)
        ep_record_bytes = int(self.memory.episodic.nbytes)
        records_total_bytes = lt_record_bytes + ep_record_bytes

        lt_cache_bytes = int(self._lt_norm_cache.nbytes) if self._lt_norm_cache is not None else 0
        ep_cache_bytes = int(self._ep_norm_cache.nbytes) if self._ep_norm_cache is not None else 0
        cache_total_bytes = lt_cache_bytes + ep_cache_bytes
        total_resident_bytes = records_total_bytes + cache_total_bytes

        mib = float(1024 * 1024)
        base.update(
            {
                "long_term_bytes": lt_record_bytes,
                "episodic_bytes": ep_record_bytes,
                "records_total_bytes": records_total_bytes,
                "records_total_mb": round(records_total_bytes / mib, 2),
                "lt_cache_bytes": lt_cache_bytes,
                "ep_cache_bytes": ep_cache_bytes,
                "cache_bytes": cache_total_bytes,
                "cache_mb": round(cache_total_bytes / mib, 2),
                "total_resident_bytes": total_resident_bytes,
                "total_resident_mb": round(total_resident_bytes / mib, 2),
            }
        )
        return base

    @staticmethod
    def _validate_and_cast_field(
        value: Any,
        field_name: str,
        width: int,
        *,
        batch: bool,
        expected_n: Optional[int] = None,
    ) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if batch:
            if arr.ndim != 2 or arr.shape[1] != width:
                raise ValueError(f"{field_name} expected shape (N, {width}), got {arr.shape}")
            if expected_n is not None and arr.shape[0] != expected_n:
                raise ValueError(
                    f"{field_name} batch size {arr.shape[0]} does not match expected {expected_n}"
                )
        else:
            if arr.ndim != 1 or arr.shape != (width,):
                raise ValueError(f"{field_name} expected shape ({width},), got {arr.shape}")

        if arr.size > 0:
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{field_name} contains non-finite values")
            if np.any(np.abs(arr) > _FP16_MAX):
                raise ValueError(
                    f"{field_name} contains values outside finite FP16 range [-{_FP16_MAX}, {_FP16_MAX}]"
                )
        arr_fp16 = arr.astype(np.float16)
        if arr_fp16.size > 0 and not np.all(np.isfinite(arr_fp16)):
            raise ValueError(f"{field_name} overflowed to non-finite FP16 after cast")
        return arr_fp16

    @classmethod
    def _stage_record(
        cls,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        *,
        record_dtype: np.dtype = EXPERIENCE_DTYPE,
        action_summary: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        z_16 = cls._validate_and_cast_field(z_phys, "z_phys", 96, batch=False)
        mu_16 = cls._validate_and_cast_field(mu, "mu", 16, batch=False)
        phi_16 = cls._validate_and_cast_field(phi_hat, "phi_hat", 32, batch=False)
        y_16 = cls._validate_and_cast_field(y_phys, "y_phys", 4, batch=False)
        staged = np.empty((), dtype=record_dtype)
        staged["z_phys"] = z_16
        staged["mu"] = mu_16
        staged["phi_hat"] = phi_16
        if "action_summary" in (record_dtype.names or ()):
            act_in = np.zeros(ACTION_SUMMARY_DIM, dtype=np.float32) if action_summary is None else action_summary
            staged["action_summary"] = cls._validate_and_cast_field(act_in, "action_summary", ACTION_SUMMARY_DIM, batch=False)
        staged["y_phys"] = y_16
        return staged

    @classmethod
    def _stage_batch(
        cls,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        *,
        record_dtype: np.dtype = EXPERIENCE_DTYPE,
        action_summary: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        z_16 = cls._validate_and_cast_field(z_phys, "z_phys", 96, batch=True)
        n = int(z_16.shape[0])
        mu_16 = cls._validate_and_cast_field(mu, "mu", 16, batch=True, expected_n=n)
        phi_16 = cls._validate_and_cast_field(phi_hat, "phi_hat", 32, batch=True, expected_n=n)
        y_16 = cls._validate_and_cast_field(y_phys, "y_phys", 4, batch=True, expected_n=n)
        staged = np.empty(n, dtype=record_dtype)
        if n > 0:
            staged["z_phys"] = z_16
            staged["mu"] = mu_16
            staged["phi_hat"] = phi_16
            if "action_summary" in (record_dtype.names or ()):
                act_in = (
                    np.zeros((n, ACTION_SUMMARY_DIM), dtype=np.float32)
                    if action_summary is None
                    else action_summary
                )
                staged["action_summary"] = cls._validate_and_cast_field(
                    act_in, "action_summary", ACTION_SUMMARY_DIM, batch=True, expected_n=n
                )
            staged["y_phys"] = y_16
        return staged

    def _commit_single(self, tier: str, staged: np.ndarray, *, overwrite_idx: Optional[int] = None) -> None:
        if tier == "lt":
            backing = self.memory.long_term
            cap = len(backing)
            if overwrite_idx is not None:
                active = self.active_long_term_count
                if not (0 <= overwrite_idx < active):
                    raise IndexError(f"long_term index {overwrite_idx} out of active range [0, {active})")
                idx = int(overwrite_idx)
            else:
                idx = self.memory.long_term_count % cap
            backing.flags.writeable = True
            try:
                backing[idx] = staged
            finally:
                backing.flags.writeable = False
            if overwrite_idx is None:
                self.memory.long_term_count += 1
            self.memory._lt_version = int(getattr(self.memory, "_lt_version", 0)) + 1
            self._lt_norm_cache = None
            self._lt_cache_state = None
        elif tier == "ep":
            backing = self.memory.episodic
            cap = len(backing)
            if overwrite_idx is not None:
                active = self.active_episodic_count
                if not (0 <= overwrite_idx < active):
                    raise IndexError(f"episodic index {overwrite_idx} out of active range [0, {active})")
                idx = int(overwrite_idx)
            else:
                idx = self.memory.episodic_count % cap
            backing.flags.writeable = True
            try:
                backing[idx] = staged
            finally:
                backing.flags.writeable = False
            if overwrite_idx is None:
                self.memory.episodic_count += 1
            self.memory._ep_version = int(getattr(self.memory, "_ep_version", 0)) + 1
            self._ep_norm_cache = None
            self._ep_cache_state = None
        else:
            raise ValueError(f"Unknown tier '{tier}'")

    def _commit_batch(self, tier: str, staged: np.ndarray) -> None:
        n = int(staged.shape[0])
        if n == 0:
            return
        if tier == "lt":
            backing = self.memory.long_term
            cap = len(backing)
            start = self.memory.long_term_count
            if n >= cap:
                indices = (np.arange(n - cap, n) + start) % cap
                to_write = staged[-cap:]
            else:
                indices = (np.arange(n) + start) % cap
                to_write = staged
            backing.flags.writeable = True
            try:
                backing[indices] = to_write
            finally:
                backing.flags.writeable = False
            self.memory.long_term_count += n
            self.memory._lt_version = int(getattr(self.memory, "_lt_version", 0)) + 1
            self._lt_norm_cache = None
            self._lt_cache_state = None
        elif tier == "ep":
            backing = self.memory.episodic
            cap = len(backing)
            start = self.memory.episodic_count
            if n >= cap:
                indices = (np.arange(n - cap, n) + start) % cap
                to_write = staged[-cap:]
            else:
                indices = (np.arange(n) + start) % cap
                to_write = staged
            backing.flags.writeable = True
            try:
                backing[indices] = to_write
            finally:
                backing.flags.writeable = False
            self.memory.episodic_count += n
            self.memory._ep_version = int(getattr(self.memory, "_ep_version", 0)) + 1
            self._ep_norm_cache = None
            self._ep_cache_state = None
        else:
            raise ValueError(f"Unknown tier '{tier}'")

    def add_long_term(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        action_summary: Optional[np.ndarray] = None,
    ) -> None:
        staged = self._stage_record(
            z_phys, mu, phi_hat, y_phys, record_dtype=self.record_dtype, action_summary=action_summary
        )
        self._commit_single("lt", staged)

    def add_long_term_batch(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        action_summary: Optional[np.ndarray] = None,
    ) -> None:
        staged = self._stage_batch(
            z_phys, mu, phi_hat, y_phys, record_dtype=self.record_dtype, action_summary=action_summary
        )
        self._commit_batch("lt", staged)

    def update_long_term(
        self,
        index: int,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        action_summary: Optional[np.ndarray] = None,
    ) -> None:
        """Atomically update an existing active long-term record and bump cache version."""
        staged = self._stage_record(
            z_phys, mu, phi_hat, y_phys, record_dtype=self.record_dtype, action_summary=action_summary
        )
        self._commit_single("lt", staged, overwrite_idx=int(index))

    def add_episodic(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        action_summary: Optional[np.ndarray] = None,
    ) -> None:
        staged = self._stage_record(
            z_phys, mu, phi_hat, y_phys, record_dtype=self.record_dtype, action_summary=action_summary
        )
        self._commit_single("ep", staged)

    def add_episodic_batch(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        action_summary: Optional[np.ndarray] = None,
    ) -> None:
        staged = self._stage_batch(
            z_phys, mu, phi_hat, y_phys, record_dtype=self.record_dtype, action_summary=action_summary
        )
        self._commit_batch("ep", staged)

    def update_episodic(
        self,
        index: int,
        z_phys: np.ndarray,
        mu: np.ndarray,
        phi_hat: np.ndarray,
        y_phys: np.ndarray,
        action_summary: Optional[np.ndarray] = None,
    ) -> None:
        """Atomically update an existing active episodic record and bump cache version."""
        staged = self._stage_record(
            z_phys, mu, phi_hat, y_phys, record_dtype=self.record_dtype, action_summary=action_summary
        )
        self._commit_single("ep", staged, overwrite_idx=int(index))

    def clone_filtered_or_permuted(
        self,
        *,
        exclude_mu: Optional[np.ndarray] = None,
        mu_tol: float = 1e-3,
        permute_outcomes_seed: Optional[int] = None,
        permute_morphology_seed: Optional[int] = None,
    ) -> "CrossEmbodimentExperienceStore":
        """Build a clean ablation store: filter out target-robot self experience or permute (mu, a) <-> y links."""
        n_lt = self.active_long_term_count
        recs = self.memory.long_term[:n_lt].copy()
        if exclude_mu is not None and len(recs) > 0:
            ex_mu = np.asarray(exclude_mu, dtype=np.float32).reshape(16)
            dists = np.linalg.norm(recs["mu"].astype(np.float32) - ex_mu[None, :], axis=-1)
            recs = recs[dists > float(mu_tol)]
        if permute_outcomes_seed is not None and len(recs) > 1:
            rng = np.random.default_rng(int(permute_outcomes_seed))
            perm = rng.permutation(len(recs))
            recs["y_phys"] = recs["y_phys"][perm]
        if permute_morphology_seed is not None and len(recs) > 1:
            rng = np.random.default_rng(int(permute_morphology_seed))
            perm = rng.permutation(len(recs))
            recs["mu"] = recs["mu"][perm]
            recs["phi_hat"] = recs["phi_hat"][perm]
            if "action_summary" in (recs.dtype.names or ()):
                recs["action_summary"] = recs["action_summary"][perm]
        out_store = CrossEmbodimentExperienceStore(
            long_term_capacity=max(1, len(self.memory.long_term)),
            episodic_capacity=max(1, len(self.memory.episodic)),
            action_conditioned=self.action_conditioned,
        )
        if len(recs) > 0:
            act_batch = (
                recs["action_summary"].astype(np.float32)
                if "action_summary" in (recs.dtype.names or ())
                else None
            )
            out_store.add_long_term_batch(
                recs["z_phys"].astype(np.float32),
                recs["mu"].astype(np.float32),
                recs["phi_hat"].astype(np.float32),
                recs["y_phys"].astype(np.float32),
                action_summary=act_batch,
            )
        out_store.warmup_index()
        return out_store

    def _refresh_lt_cache(self) -> Optional[np.ndarray]:
        n = self.active_long_term_count
        if n == 0:
            self._lt_norm_cache = None
            self._lt_cache_state = None
            return None
        expected_state = (self.long_term_version, self.memory.long_term_count, id(self.memory.long_term))
        if self._lt_norm_cache is None or self._lt_cache_state != expected_state:
            self.memory.long_term.flags.writeable = False
            z = self.memory.long_term[:n]["z_phys"].astype(np.float32)
            norms = np.linalg.norm(z, axis=-1, keepdims=True)
            cache = np.ascontiguousarray(z / np.maximum(1e-6, norms))
            cache.flags.writeable = False
            self._lt_norm_cache = cache
            self._lt_cache_state = expected_state
        return self._lt_norm_cache

    def _refresh_ep_cache(self) -> Optional[np.ndarray]:
        n = self.active_episodic_count
        if n == 0:
            self._ep_norm_cache = None
            self._ep_cache_state = None
            return None
        expected_state = (self.episodic_version, self.memory.episodic_count, id(self.memory.episodic))
        if self._ep_norm_cache is None or self._ep_cache_state != expected_state:
            self.memory.episodic.flags.writeable = False
            z = self.memory.episodic[:n]["z_phys"].astype(np.float32)
            norms = np.linalg.norm(z, axis=-1, keepdims=True)
            cache = np.ascontiguousarray(z / np.maximum(1e-6, norms))
            cache.flags.writeable = False
            self._ep_norm_cache = cache
            self._ep_cache_state = expected_state
        return self._ep_norm_cache

    def warmup_index(self) -> None:
        """Pre-build normalized FP32 lookup matrices so runtime queries execute in <2 ms."""
        self._refresh_lt_cache()
        self._refresh_ep_cache()

    @staticmethod
    def _topk_cosine(q_norm: np.ndarray, mat_norm: Optional[np.ndarray], k: int) -> Tuple[np.ndarray, np.ndarray]:
        if mat_norm is None or len(mat_norm) == 0 or k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        n = mat_norm.shape[0]
        k_eff = min(k, n)
        sims = mat_norm @ q_norm  # (N,) fast BLAS gemv
        if k_eff == n:
            top_idx = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, k_eff - 1)[:k_eff]
            top_idx = part[np.argsort(-sims[part])]
        return top_idx.astype(np.int64), sims[top_idx].astype(np.float32)

    def retrieve_topk(
        self,
        z_phys_query: np.ndarray,
        k_long_term: int = 16,
        k_episodic: int = 8,
    ) -> RetrievalResult:
        """Retrieve Top-k most similar physical surface records from both tiers."""
        t0 = time.perf_counter()
        q = np.asarray(z_phys_query, dtype=np.float32)
        if q.ndim != 1 or q.shape != (96,):
            raise ValueError(f"z_phys_query expected shape (96,), got {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("z_phys_query must contain only finite values")
        q_norm = q / max(1e-6, float(np.linalg.norm(q)))

        lt_mat = self._refresh_lt_cache()
        ep_mat = self._refresh_ep_cache()

        lt_idx, lt_sims = self._topk_cosine(q_norm, lt_mat, k_long_term)
        ep_idx, ep_sims = self._topk_cosine(q_norm, ep_mat, k_episodic)

        lt_recs = self.memory.long_term[lt_idx].copy() if len(lt_idx) > 0 else np.empty(0, dtype=self.record_dtype)
        ep_recs = self.memory.episodic[ep_idx].copy() if len(ep_idx) > 0 else np.empty(0, dtype=self.record_dtype)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            lt_indices=lt_idx,
            lt_sims=lt_sims,
            lt_records=lt_recs,
            ep_indices=ep_idx,
            ep_sims=ep_sims,
            ep_records=ep_recs,
            query_latency_ms=dt_ms,
        )


class MorphologyTransferHead(nn.Module):
    """Cross-embodiment risk transfer head `g_omega(z_phys_far, {e_j}, mu_B, phi_hat) -> (y_hat, sigma_unc)`."""

    def __init__(
        self,
        z_dim: int = 96,
        mu_dim: int = 16,
        phi_dim: int = 32,
        y_dim: int = 4,
        hidden_dim: int = 64,
        same_surface_sim_threshold: float = 0.80,
        episodic_boost: float = 3.5,
        learned_residual_scale: float = 0.15,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.mu_dim = int(mu_dim)
        self.phi_dim = int(phi_dim)
        self.y_dim = int(y_dim)
        if self.z_dim != 96:
            raise ValueError(f"z_dim must be 96 to match EXPERIENCE_DTYPE schema, got {self.z_dim}")
        if self.mu_dim != 16:
            raise ValueError(f"mu_dim must be 16 to match EXPERIENCE_DTYPE schema, got {self.mu_dim}")
        if self.phi_dim != 32:
            raise ValueError(f"phi_dim must be 32 to match EXPERIENCE_DTYPE schema, got {self.phi_dim}")
        if self.y_dim != len(_FALLBACK_Y_PHYS):
            raise ValueError(
                f"y_dim must be {len(_FALLBACK_Y_PHYS)} to match EXPERIENCE_DTYPE schema, got {self.y_dim}"
            )
        self.same_surface_sim_threshold = float(same_surface_sim_threshold)
        self.episodic_boost = float(episodic_boost)
        self.learned_residual_scale = float(learned_residual_scale)

        # Pairwise compatibility & residual transfer MLP for fine-tuning on offline datasets
        pair_in = z_dim + (mu_dim * 2) + (phi_dim * 2) + y_dim
        self.attn_net = nn.Sequential(
            nn.Linear(pair_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.residual_net = nn.Sequential(
            nn.Linear(z_dim + mu_dim + phi_dim + y_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, y_dim + 1),  # delta_y (4) + log_unc (1)
        )

    @staticmethod
    def _kernel_weights(
        sims: np.ndarray,
        rec_mu: np.ndarray,
        rec_phi: np.ndarray,
        target_mu_norm: np.ndarray,
        target_phi: np.ndarray,
        tau_surf: float = 0.15,
        tau_emb: float = 4.0,
        rec_action: Optional[np.ndarray] = None,
        target_action: Optional[np.ndarray] = None,
        tau_action: float = 1.2,
    ) -> np.ndarray:
        if len(sims) == 0:
            return np.empty(0, dtype=np.float32)
        rec_mu_norm = normalize_mu_16d(rec_mu.astype(np.float32))
        d_mu2 = np.sum((rec_mu_norm - target_mu_norm[None, :]) ** 2, axis=-1)
        d_phi2 = np.sum((rec_phi.astype(np.float32) - target_phi[None, :]) ** 2, axis=-1)
        # Surface similarity dominates; embodiment-dynamics & executed-action similarity reweight neighbors
        surf_log = (np.clip(sims, -1.0, 1.0) - 1.0) / max(1e-4, tau_surf)
        emb_log = -(d_mu2 + 0.25 * d_phi2) / max(1e-4, tau_emb)
        act_log = np.zeros_like(surf_log)
        if rec_action is not None and target_action is not None:
            ra = np.asarray(rec_action, dtype=np.float32)
            ta = np.asarray(target_action, dtype=np.float32).reshape(ACTION_SUMMARY_DIM)
            scale = np.array([1.5, 1.0, 1.0, 1.0], dtype=np.float32)
            d_act2 = np.sum(((ra - ta[None, :]) / scale[None, :]) ** 2, axis=-1)
            act_log = -d_act2 / max(1e-4, float(tau_action))
        logits = surf_log + emb_log + act_log
        logits -= float(np.max(logits))
        w = np.exp(logits).astype(np.float32)
        return w

    def _fallback_torch(
        self,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_base = torch.tensor(_FALLBACK_Y_PHYS, device=device, dtype=dtype)
        y_hat = y_base.unsqueeze(0).expand(bsz, -1).clone()
        sigma_unc = torch.full((bsz,), _FALLBACK_SIGMA_UNC, device=device, dtype=dtype)
        weights = torch.empty((bsz, 0), device=device, dtype=dtype)
        return y_hat, sigma_unc, weights

    def _forward_torch_core(
        self,
        z_query: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
        rec_z: torch.Tensor,
        rec_mu: torch.Tensor,
        rec_phi: torch.Tensor,
        rec_y: torch.Tensor,
        rec_logit_bias: Optional[torch.Tensor] = None,
        rec_action: Optional[torch.Tensor] = None,
        target_action: Optional[torch.Tensor] = None,
        tau_action: float = 1.2,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared differentiable learned transfer path used by both training and learned inference."""
        bsz, k, _ = rec_z.shape
        if k == 0:
            return self._fallback_torch(bsz=bsz, device=z_query.device, dtype=z_query.dtype)

        mu_b_n = normalize_mu_16d(mu_b)
        rec_mu_n = normalize_mu_16d(rec_mu)

        zq_exp = z_query.unsqueeze(1).expand(-1, k, -1)
        mub_exp = mu_b_n.unsqueeze(1).expand(-1, k, -1)
        phi_exp = phi_hat.unsqueeze(1).expand(-1, k, -1)

        pair_feat = torch.cat([zq_exp * rec_z, mub_exp, rec_mu_n, phi_exp, rec_phi, rec_y], dim=-1)
        attn_logits = self.attn_net(pair_feat).squeeze(-1)  # (B, K)
        # Combine learned attention with physical cosine similarity prior (+ optional action kernel + episodic boost)
        cos_sim_raw = F.cosine_similarity(zq_exp, rec_z, dim=-1)  # (B, K)
        logits = attn_logits + cos_sim_raw * 5.0
        if rec_action is not None and target_action is not None:
            act_scale = torch.tensor([1.5, 1.0, 1.0, 1.0], device=rec_action.device, dtype=rec_action.dtype).view(1, 1, ACTION_SUMMARY_DIM)
            ta_exp = target_action.view(bsz, 1, ACTION_SUMMARY_DIM).expand(-1, k, -1)
            d_act2 = torch.sum(((rec_action - ta_exp) / act_scale) ** 2, dim=-1)
            logits = logits - d_act2 / max(1e-4, float(tau_action))
        if rec_logit_bias is not None:
            logits = logits + rec_logit_bias
        weights = F.softmax(logits, dim=-1)
        y_agg = torch.sum(weights.unsqueeze(-1) * rec_y, dim=1)

        ctx = torch.cat([z_query, mu_b_n, phi_hat, y_agg], dim=-1)
        delta_out = self.residual_net(ctx)
        y_raw = y_agg + self.learned_residual_scale * delta_out[:, : self.y_dim]
        y_hat = torch.stack(
            [
                torch.clamp(y_raw[:, 0], 0.0, 1.0),
                torch.clamp(y_raw[:, 1], min=0.0),
                torch.clamp(y_raw[:, 2], min=0.0),
                torch.clamp(y_raw[:, 3], 0.0, 1.0),
            ],
            dim=-1,
        )
        sigma_unc = F.softplus(delta_out[:, self.y_dim]) + (1.0 - cos_sim_raw.max(dim=1).values).clamp(min=0.0)
        return y_hat, sigma_unc, weights

    def forward_torch(
        self,
        z_query: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
        rec_z: torch.Tensor,
        rec_mu: torch.Tensor,
        rec_phi: torch.Tensor,
        rec_y: torch.Tensor,
        rec_logit_bias: Optional[torch.Tensor] = None,
        rec_action: Optional[torch.Tensor] = None,
        target_action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable PyTorch transfer forward over `(B, K, ...)` retrieved neighbors."""
        y_hat, sigma_unc, _ = self._forward_torch_core(
            z_query=z_query,
            mu_b=mu_b,
            phi_hat=phi_hat,
            rec_z=rec_z,
            rec_mu=rec_mu,
            rec_phi=rec_phi,
            rec_y=rec_y,
            rec_logit_bias=rec_logit_bias,
            rec_action=rec_action,
            target_action=target_action,
        )
        return y_hat, sigma_unc

    @torch.inference_mode()
    def predict(
        self,
        z_phys_far: np.ndarray,
        retrieval: RetrievalResult,
        mu_b: np.ndarray,
        phi_hat: np.ndarray,
        apply_learned_residual: bool = False,
        action_query: Optional[np.ndarray] = None,
    ) -> RiskPrediction:
        """Predict `(y_hat_phys, sigma_unc)` with episodic residual recalibration."""
        z_q = np.asarray(z_phys_far, dtype=np.float32).reshape(self.z_dim)
        mu_vec = np.asarray(mu_b, dtype=np.float32).reshape(self.mu_dim)
        mu_norm = normalize_mu_16d(mu_vec)
        phi_vec = np.asarray(phi_hat, dtype=np.float32).reshape(self.phi_dim)

        has_lt = len(retrieval.lt_records) > 0
        has_ep = len(retrieval.ep_records) > 0

        if not has_lt and not has_ep:
            return RiskPrediction(
                y_hat_phys=np.array(_FALLBACK_Y_PHYS, dtype=np.float32),
                sigma_unc=_FALLBACK_SIGMA_UNC,
                episodic_recalibrated=False,
                episodic_weight_used=0.0,
                max_surface_sim=0.0,
                query_latency_ms=retrieval.query_latency_ms,
            )

        # Populated-tier maximum cosine similarity (never fabricate 0.0 for an empty tier)
        populated_max_sims = []
        if has_lt:
            populated_max_sims.append(float(np.max(retrieval.lt_sims)))
        if has_ep:
            populated_max_sims.append(float(np.max(retrieval.ep_sims)))
        max_sim = max(populated_max_sims)

        # Determine same-surface episodic matches & mask out below-threshold episodic records when recalibrating
        episodic_recal = False
        ep_sims_used = retrieval.ep_sims
        ep_recs_used = retrieval.ep_records
        if has_ep:
            same_surface_mask = retrieval.ep_sims >= self.same_surface_sim_threshold
            if np.any(same_surface_mask):
                episodic_recal = True
                ep_sims_used = retrieval.ep_sims[same_surface_mask]
                ep_recs_used = retrieval.ep_records[same_surface_mask]

        # Shared learned neural forward path (attention + residual net + learned uncertainty)
        if apply_learned_residual:
            recs_list = []
            bias_parts = []
            n_lt = len(retrieval.lt_records) if has_lt else 0
            n_ep_used = len(ep_recs_used) if has_ep else 0
            if has_lt:
                recs_list.append(retrieval.lt_records)
                if episodic_recal:
                    bias_parts.append(np.zeros(n_lt, dtype=np.float32))
            if has_ep:
                recs_list.append(ep_recs_used)
                if episodic_recal:
                    ep_bias = float(math.log(max(1e-6, self.episodic_boost))) if has_lt else 0.0
                    bias_parts.append(np.full(n_ep_used, ep_bias, dtype=np.float32))

            recs_cat = np.concatenate(recs_list, axis=0)
            param = next(self.parameters())
            device, dtype = param.device, param.dtype
            z_q_t = torch.from_numpy(z_q).unsqueeze(0).to(device=device, dtype=dtype)
            mu_b_t = torch.from_numpy(mu_vec).unsqueeze(0).to(device=device, dtype=dtype)
            phi_t = torch.from_numpy(phi_vec).unsqueeze(0).to(device=device, dtype=dtype)
            rec_z_t = torch.from_numpy(recs_cat["z_phys"].astype(np.float32)).unsqueeze(0).to(device=device, dtype=dtype)
            rec_mu_t = torch.from_numpy(recs_cat["mu"].astype(np.float32)).unsqueeze(0).to(device=device, dtype=dtype)
            rec_phi_t = torch.from_numpy(recs_cat["phi_hat"].astype(np.float32)).unsqueeze(0).to(device=device, dtype=dtype)
            rec_y_t = torch.from_numpy(recs_cat["y_phys"].astype(np.float32)).unsqueeze(0).to(device=device, dtype=dtype)
            rec_act_t: Optional[torch.Tensor] = None
            tgt_act_t: Optional[torch.Tensor] = None
            if action_query is not None and "action_summary" in (recs_cat.dtype.names or ()):
                aq_np = np.asarray(action_query, dtype=np.float32).reshape(1, ACTION_SUMMARY_DIM)
                rec_act_t = torch.from_numpy(recs_cat["action_summary"].astype(np.float32)).unsqueeze(0).to(device=device, dtype=dtype)
                tgt_act_t = torch.from_numpy(aq_np).to(device=device, dtype=dtype)
            bias_t: Optional[torch.Tensor] = None
            if episodic_recal and has_lt and self.episodic_boost != 1.0:
                bias_t = torch.from_numpy(np.concatenate(bias_parts, axis=0)).unsqueeze(0).to(device=device, dtype=dtype)

            was_training = self.training
            self.eval()
            try:
                y_hat_t, sigma_unc_t, weights_t = self._forward_torch_core(
                    z_query=z_q_t,
                    mu_b=mu_b_t,
                    phi_hat=phi_t,
                    rec_z=rec_z_t,
                    rec_mu=rec_mu_t,
                    rec_phi=rec_phi_t,
                    rec_y=rec_y_t,
                    rec_logit_bias=bias_t,
                    rec_action=rec_act_t,
                    target_action=tgt_act_t,
                )
            finally:
                if was_training:
                    self.train()

            y_hat = y_hat_t[0].detach().to(device="cpu", dtype=torch.float32).numpy()
            sigma_unc = float(sigma_unc_t[0].detach().to(device="cpu", dtype=torch.float32).item())
            ep_weight_share = (
                float(weights_t[0, n_lt:].sum().detach().to(device="cpu", dtype=torch.float32).item())
                if has_ep
                else 0.0
            )
            return RiskPrediction(
                y_hat_phys=y_hat,
                sigma_unc=sigma_unc,
                episodic_recalibrated=episodic_recal,
                episodic_weight_used=ep_weight_share,
                max_surface_sim=float(max_sim),
                query_latency_ms=retrieval.query_latency_ms,
            )

        act_q_vec: Optional[np.ndarray] = (
            None if action_query is None else np.asarray(action_query, dtype=np.float32).reshape(ACTION_SUMMARY_DIM)
        )
        # 1. Cross-embodiment long-term baseline estimate (non-parametric kernel path, action-conditioned if available)
        y_lt = np.zeros(self.y_dim, dtype=np.float32)
        if has_lt:
            lt_act = (
                retrieval.lt_records["action_summary"]
                if "action_summary" in (retrieval.lt_records.dtype.names or ())
                else None
            )
            w_lt = self._kernel_weights(
                retrieval.lt_sims,
                retrieval.lt_records["mu"],
                retrieval.lt_records["phi_hat"],
                mu_norm,
                phi_vec,
                rec_action=lt_act,
                target_action=act_q_vec,
            )
            lt_w_sum = float(np.sum(w_lt))
            y_lt_mat = retrieval.lt_records["y_phys"].astype(np.float32)
            y_lt = np.sum(w_lt[:, None] * y_lt_mat, axis=0) / max(1e-6, lt_w_sum)

        # 2. Local episodic evaluation & residual recalibration when same-surface contacts exist
        ep_weight_share = 0.0
        if has_ep:
            ep_act = (
                ep_recs_used["action_summary"]
                if "action_summary" in (ep_recs_used.dtype.names or ())
                else None
            )
            w_ep = self._kernel_weights(
                ep_sims_used,
                ep_recs_used["mu"],
                ep_recs_used["phi_hat"],
                mu_norm,
                phi_vec,
                rec_action=ep_act,
                target_action=act_q_vec,
            )
            y_ep_mat = ep_recs_used["y_phys"].astype(np.float32)
            y_ep = np.sum(w_ep[:, None] * y_ep_mat, axis=0) / max(1e-6, float(np.sum(w_ep)))

            if episodic_recal:
                # High-weight local episodic blend + residual shift relative to long-term prior
                alpha_ep = self.episodic_boost / (1.0 + self.episodic_boost) if has_lt else 1.0
                ep_weight_share = alpha_ep
                residual = (y_ep - y_lt) if has_lt else y_ep
                y_base = (y_lt + alpha_ep * residual) if has_lt else y_ep
            else:
                alpha_ep = 0.35 if has_lt else 1.0
                ep_weight_share = alpha_ep
                y_base = ((1.0 - alpha_ep) * y_lt + alpha_ep * y_ep) if has_lt else y_ep
        else:
            y_base = y_lt

        # Clamp physical outputs to valid domains
        y_hat = np.array(
            [
                float(np.clip(y_base[0], 0.0, 1.0)),  # slip
                max(0.0, float(y_base[1])),           # M_z
                max(0.0, float(y_base[2])),           # M_p
                float(np.clip(y_base[3], 0.0, 1.0)),  # fail_prob
            ],
            dtype=np.float32,
        )

        # 3. Epistemic uncertainty: combines OOD surface distance, neighbor disagreement, & morphology gap
        ood_gap = float(np.clip(1.0 - max_sim, 0.0, 2.0))

        all_y = []
        all_mu = []
        if has_lt:
            all_y.append(retrieval.lt_records["y_phys"].astype(np.float32))
            all_mu.append(normalize_mu_16d(retrieval.lt_records["mu"].astype(np.float32)))
        if has_ep:
            all_y.append(ep_recs_used["y_phys"].astype(np.float32))
            all_mu.append(normalize_mu_16d(ep_recs_used["mu"].astype(np.float32)))
        y_cat = np.concatenate(all_y, axis=0)
        mu_cat = np.concatenate(all_mu, axis=0)

        # Outcome dispersion (slip & failure probability variance)
        disp = float(np.sqrt(np.mean(np.var(y_cat[:, [0, 3]], axis=0)))) if len(y_cat) > 1 else 0.25
        min_emb_dist = float(np.min(np.linalg.norm(mu_cat - mu_norm[None, :], axis=-1)))
        emb_unc = min(0.5, 0.08 * min_emb_dist)
        recal_reduction = 0.65 if episodic_recal else 1.0

        sigma_unc = float(max(0.01, recal_reduction * (0.70 * ood_gap + 0.50 * disp + emb_unc)))
        return RiskPrediction(
            y_hat_phys=y_hat,
            sigma_unc=sigma_unc,
            episodic_recalibrated=episodic_recal,
            episodic_weight_used=float(ep_weight_share),
            max_surface_sim=float(max_sim),
            query_latency_ms=retrieval.query_latency_ms,
        )


class CrossEmbodimentExperienceRetriever:
    """High-level interface combining `CrossEmbodimentExperienceStore` & `MorphologyTransferHead`."""

    def __init__(
        self,
        store: Optional[CrossEmbodimentExperienceStore] = None,
        transfer_head: Optional[MorphologyTransferHead] = None,
        k_long_term: int = 16,
        k_episodic: int = 8,
    ) -> None:
        self.store = store or CrossEmbodimentExperienceStore()
        self.transfer_head = transfer_head or MorphologyTransferHead()
        self.k_long_term = int(k_long_term)
        self.k_episodic = int(k_episodic)

    def query_and_predict(
        self,
        z_phys_far: np.ndarray,
        mu_b: np.ndarray,
        phi_hat: np.ndarray,
        apply_learned_residual: bool = False,
        action_query: Optional[np.ndarray] = None,
    ) -> Tuple[RiskPrediction, RetrievalResult]:
        ret = self.store.retrieve_topk(
            z_phys_far,
            k_long_term=self.k_long_term,
            k_episodic=self.k_episodic,
        )
        pred = self.transfer_head.predict(
            z_phys_far=z_phys_far,
            retrieval=ret,
            mu_b=mu_b,
            phi_hat=phi_hat,
            apply_learned_residual=apply_learned_residual,
            action_query=action_query,
        )
        return pred, ret


def _run_module_smoke() -> None:
    rng = np.random.default_rng(42)
    store = CrossEmbodimentExperienceStore()
    fp = store.memory_footprint_mb()
    assert fp["record_bytes"] == 296
    assert abs(fp["long_term_mb"] - 14.11) < 0.05
    assert abs(fp["episodic_mb"] - 1.41) < 0.05

    # Populate full 50,000 long-term experiences
    n_lt = 50_000
    z_lt = rng.normal(0.0, 1.0, size=(n_lt, 96)).astype(np.float32)
    mu_lt = rng.uniform(0.1, 1.0, size=(n_lt, 16)).astype(np.float32)
    phi_lt = rng.normal(0.0, 0.2, size=(n_lt, 32)).astype(np.float32)
    y_lt = rng.uniform(0.0, 0.3, size=(n_lt, 4)).astype(np.float32)
    store.add_long_term_batch(z_lt, mu_lt, phi_lt, y_lt)
    store.warmup_index()

    retriever = CrossEmbodimentExperienceRetriever(store=store)
    q = z_lt[1234] + rng.normal(0.0, 0.05, size=96).astype(np.float32)
    mu_b = mu_lt[1234]
    phi_b = np.zeros(32, dtype=np.float32)

    # Measure Top-k query latency across 10 calls
    latencies = []
    for _ in range(10):
        pred, ret = retriever.query_and_predict(q, mu_b, phi_b)
        latencies.append(ret.query_latency_ms)
    med_ms = float(np.median(latencies))

    # Add same-surface high-slip episodic feedback and verify residual recalibration
    for _ in range(5):
        store.add_episodic(q, mu_b, phi_b, np.array([0.85, 3.0, 220.0, 0.90], dtype=np.float32))
    store.warmup_index()
    pred_recal, _ = retriever.query_and_predict(q, mu_b, phi_b)
    assert pred_recal.episodic_recalibrated
    assert pred_recal.y_hat_phys[0] > pred.y_hat_phys[0] + 0.25

    # Verify 304-byte action-conditioned schema & action-sensitive risk differentiation
    ac_store = CrossEmbodimentExperienceStore(long_term_capacity=64, episodic_capacity=16, action_conditioned=True)
    assert ac_store.memory_footprint_mb()["record_bytes"] == 304
    z_test = rng.normal(size=96).astype(np.float32)
    mu_test = np.ones(16, dtype=np.float32) * 50.0
    phi_test = np.zeros(32, dtype=np.float32)
    ac_store.add_long_term(
        z_test, mu_test, phi_test,
        np.array([0.08, 0.4, 20.0, 0.05], dtype=np.float32),
        action_summary=np.array([0.35, 0.0, 0.20, 0.0], dtype=np.float32),
    )
    ac_store.add_long_term(
        z_test, mu_test, phi_test,
        np.array([0.85, 3.2, 95.0, 0.92], dtype=np.float32),
        action_summary=np.array([1.80, 0.95, 0.20, 0.0], dtype=np.float32),
    )
    ac_ret = CrossEmbodimentExperienceRetriever(store=ac_store, k_long_term=2, k_episodic=0)
    pred_slow, _ = ac_ret.query_and_predict(
        z_test, mu_test, phi_test, action_query=np.array([0.35, 0.0, 0.20, 0.0], dtype=np.float32)
    )
    pred_fast, _ = ac_ret.query_and_predict(
        z_test, mu_test, phi_test, action_query=np.array([1.80, 0.95, 0.20, 0.0], dtype=np.float32)
    )
    assert pred_fast.y_hat_phys[3] > pred_slow.y_hat_phys[3] + 0.35

    print(
        f"[OK] experience_retriever smoke passed: footprint={fp}, "
        f"50k_median_query_ms={med_ms:.2f} ms, "
        f"slip_prior={pred.y_hat_phys[0]:.3f} -> slip_recal={pred_recal.y_hat_phys[0]:.3f}, "
        f"action_cond_fail={pred_slow.y_hat_phys[3]:.3f}->{pred_fast.y_hat_phys[3]:.3f}, "
        f"sigma_unc={pred_recal.sigma_unc:.3f}"
    )


if __name__ == "__main__":
    _run_module_smoke()
