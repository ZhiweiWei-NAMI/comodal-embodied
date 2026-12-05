"""Gilbert-Elliott Correlated Burst-Loss Channel & Wire-Header-Only AoI Fallback (Stage 2 Branch B, node_024).

Implements the exact 2-state Markov correlated packet-loss channel and Age-of-Information (AoI)
accounting specified in the Stage 2 R1 design (`#304`, `#312`):

1. **Exact 2-State Markov Chain (`G = 0` Good/Deliver, `B = 1` Bad/Drop)**:
   - Stationary loss rate ``pi_B = p_GB / (p_GB + p_BG) = target_loss_rate`` (default ``0.50``).
   - Mean Bad burst length ``E[L_B] = 1 / p_BG = L_burst`` for correlated regimes
     ``L_burst in {3, 5, 10}`` (at ``pi_B = 0.50``: ``p_BG = p_GB = 1 / L_burst`` = ``1/3``, ``0.20``, ``0.10``).
   - Uncorrelated control ``L_burst = 1`` uses i.i.d. ``Bernoulli(pi_B)``
     (``p_GB = pi_B``, ``p_BG = 1 - pi_B`` = ``0.50 / 0.50``, explicitly tagged ``l_burst_mode="iid_control"``
     so it avoids periodic ``p_GB = p_BG = 1.0`` alternation).
   - Initial state ``S_0 ~ Bernoulli(pi_B)`` so every packet ``k >= 0`` has exact marginal drop rate ``pi_B``.
2. **Exact Per-Tick Age-of-Information (AoI) & Sender-Side Wire Accounting**:
   - ``AoI(t) = t - t_rx_sent(t)`` for the newest packet with ``deliver_time_s <= t``.
   - Explicit ``is_fresh`` flag on every receive call so receivers NEVER re-query live UAV sensors
     or double-count wire bytes on dropped/delayed ticks.
   - Tracks ``initial_outage_s``, ``p50_aoi_s``, ``p95_aoi_s``, ``max_aoi_s``, ``empirical_drop_rate``,
     ``mean_bad_burst_len``, ``tx_wire_bytes_total``, and ``rx_fresh_wire_bytes_total``.
3. **Wire-Header-Only AoI Uncertainty-Inflation Fallback**:
   - ``compute_aoi_effective_sigma(sigma_unc, aoi_s, tau_grace=0.6, beta_aoi=0.22)``
     reads ONLY wire-header ``AoI(t)`` (never channel parameters ``L_burst`` or ``p_GB``) and feeds
     directly into ``ConfidenceGatedFlowGuidance.compute_gate_coefficient``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import numpy as np

from u_physreuse.eval.griffin_perturbations import _snapshot_payload

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

GILBERT_ELLIOTT_BURST_LENGTHS: Tuple[int, ...] = (1, 3, 5, 10)


def _enforce_nice_ge_10() -> int:
    cur = os.nice(0)
    if cur < 10:
        cur = os.nice(10 - cur)
    if cur < 10:
        raise RuntimeError(f"Failed to enforce os.nice >= 10 (got {cur})")
    return int(cur)


@dataclass(frozen=True)
class GilbertElliottConfig:
    """Exact 2-state Gilbert-Elliott Markov burst-loss + delay channel parameters."""

    l_burst: int = 5
    target_loss_rate: float = 0.50
    comm_latency_ms: float = 400.0
    buffer_capacity: int = 256
    seed: int = 0
    condition_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.l_burst, (int, np.integer)) or int(self.l_burst) < 1:
            raise ValueError(f"l_burst must be an integer >= 1, got {self.l_burst!r}")
        if not (0.0 <= float(self.target_loss_rate) <= 1.0):
            raise ValueError(f"target_loss_rate must be in [0, 1], got {self.target_loss_rate}")
        if not (0.0 <= float(self.comm_latency_ms) <= 5000.0):
            raise ValueError(f"comm_latency_ms must be in [0, 5000], got {self.comm_latency_ms}")
        if int(self.buffer_capacity) < 1:
            raise ValueError(f"buffer_capacity must be >= 1, got {self.buffer_capacity}")
        # Validate feasibility of exact stationary transition probabilities
        p_gb, p_bg = self.transition_probs()
        if not (0.0 <= p_gb <= 1.0 and 0.0 <= p_bg <= 1.0):
            raise ValueError(
                f"Infeasible Gilbert-Elliott parameters (l_burst={self.l_burst}, "
                f"target_loss_rate={self.target_loss_rate}): p_GB={p_gb:.4f}, p_BG={p_bg:.4f}"
            )

    @property
    def l_burst_mode(self) -> str:
        return "iid_control" if int(self.l_burst) == 1 else "markov_burst"

    def transition_probs(self) -> Tuple[float, float]:
        """Return exact ``(p_GB, p_BG)`` giving stationary loss ``pi_B`` and mean burst ``L_burst``."""
        pi_b = float(self.target_loss_rate)
        if pi_b <= 0.0:
            return 0.0, 1.0
        if pi_b >= 1.0:
            return 1.0, 0.0
        if int(self.l_burst) == 1:
            # Uncorrelated i.i.d. Bernoulli(pi_B): avoids periodic p_GB=p_BG=1.0 alternation
            return pi_b, 1.0 - pi_b
        p_bg = 1.0 / float(self.l_burst)
        p_gb = p_bg * (pi_b / (1.0 - pi_b))
        return p_gb, p_bg

    @property
    def resolved_condition_id(self) -> str:
        if self.condition_id:
            return self.condition_id
        loss_pct = int(round(100.0 * float(self.target_loss_rate)))
        lat_ms = int(round(float(self.comm_latency_ms)))
        return f"ge_lat{lat_ms}ms_loss{loss_pct}pct_L{int(self.l_burst)}"


@dataclass(frozen=True)
class ReceiveResult:
    """Receiver view of the newest deliverable packet plus exact AoI and freshness status."""

    payload: Optional[Any]
    aoi_s: Optional[float]
    is_fresh: bool
    seq_id: int
    sent_timestamp_s: Optional[float]
    in_initial_outage: bool


@dataclass
class _GEQueuedPacket:
    send_time_s: float
    gen_time_s: float
    deliver_time_s: float
    seq_id: int
    payload: Any
    has_explicit_gen_ts: bool


def _extract_gen_time_s(payload: Any, fallback_ts: float) -> Tuple[float, bool]:
    """Extract true sensor capture timestamp ``sent_timestamp_s`` from payload when present."""
    raw: Any = None
    if isinstance(payload, dict) and "sent_timestamp_s" in payload:
        raw = payload["sent_timestamp_s"]
    elif hasattr(payload, "sent_timestamp_s"):
        raw = getattr(payload, "sent_timestamp_s")
    if raw is not None:
        val = float(raw)
        if math.isfinite(val):
            if val > float(fallback_ts) + 1e-6:
                raise ValueError(
                    f"Future capture timestamp sent_timestamp_s={val:.6f} > send timestamp_s={fallback_ts:.6f}"
                )
            return min(val, float(fallback_ts)), True
    return float(fallback_ts), False


def _is_zero_placeholder_payload(payload: Any) -> bool:
    """Return True if payload is an explicit Arm-5 zeroed placeholder (never clears initial outage)."""
    if isinstance(payload, dict) and payload.get("codec_mode") == "zero":
        return True
    if getattr(payload, "codec_mode", None) == "zero":
        return True
    return False


def _infer_wire_bytes(payload: Any) -> int:
    """Extract sender-side serialized wire byte count from a packet payload when not explicitly passed."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return int(len(payload))
    if isinstance(payload, dict):
        if "wire_bytes" in payload and payload["wire_bytes"] is not None:
            return int(payload["wire_bytes"])
        for key in ("payload_bytes", "pq_bytes", "pq8_bytes", "pq16_bytes", "jpeg_bytes", "wire_frame"):
            val = payload.get(key)
            if isinstance(val, (bytes, bytearray, memoryview)):
                return int(len(val))
    if hasattr(payload, "wire_bytes"):
        return int(getattr(payload, "wire_bytes"))
    if hasattr(payload, "payload_bytes"):
        pb = getattr(payload, "payload_bytes")
        if isinstance(pb, (bytes, bytearray, memoryview)):
            return int(len(pb))
    return 0


class GilbertElliottChannelBuffer:
    """Delayed 2-state Gilbert-Elliott burst-loss channel with exact AoI & wire-byte accounting.

    API-compatible with ``CommunicationChannelBuffer`` (``send``, ``receive_latest``, ``stats``)
    while also offering ``receive_with_aoi`` with an explicit ``is_fresh`` flag so receivers never
    re-query live sensors or double-count wire bytes on dropped/delayed ticks.
    """

    def __init__(
        self,
        config: Optional[GilbertElliottConfig] = None,
        *,
        l_burst: Optional[int] = None,
        target_loss_rate: Optional[float] = None,
        comm_latency_ms: Optional[float] = None,
        buffer_capacity: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        if config is None:
            config = GilbertElliottConfig(
                l_burst=5 if l_burst is None else int(l_burst),
                target_loss_rate=0.50 if target_loss_rate is None else float(target_loss_rate),
                comm_latency_ms=400.0 if comm_latency_ms is None else float(comm_latency_ms),
                buffer_capacity=256 if buffer_capacity is None else int(buffer_capacity),
                seed=0 if seed is None else int(seed),
            )
        self.config = config
        self.p_gb, self.p_bg = config.transition_probs()
        self.comm_latency_s = float(config.comm_latency_ms) / 1000.0
        self.buffer: Deque[_GEQueuedPacket] = deque(maxlen=int(config.buffer_capacity))
        self.rng = np.random.default_rng(int(config.seed))

        # Initial stationary state S_0 ~ Bernoulli(pi_B): 0 = Good (deliver), 1 = Bad (drop)
        self._state_bad: bool = bool(float(self.rng.random()) < float(config.target_loss_rate))
        self._last_send_ts: Optional[float] = None

        self.packets_sent: int = 0
        self.packets_dropped: int = 0
        self.packets_delivered: int = 0
        self._last_delivered_seq: int = -1
        self._last_delivered_gen_ts: float = -1e18
        self._last_delivered_pkt: Optional[_GEQueuedPacket] = None
        self._wire_bytes_by_seq: Dict[int, int] = {}
        self.tx_wire_bytes_total: int = 0
        self.rx_fresh_wire_bytes_total: int = 0

        # Empirical Bad-burst run-length tracking
        self._cur_bad_run: int = 0
        self._bad_run_lengths: List[int] = []

        # Exact AoI and poll-cadence-independent initial outage tracking
        self._episode_start_s: Optional[float] = None
        self._first_delivery_s: Optional[float] = None
        self._initial_outage_s: float = 0.0
        self._aoi_samples_s: List[float] = []
        self._drop_history: List[int] = []

    def _step_markov_drop(self) -> bool:
        """Advance 2-state Markov chain by one transmit slot and return True if dropped (Bad state)."""
        if self.packets_sent == 0:
            is_bad = self._state_bad
        else:
            u = float(self.rng.random())
            if self._state_bad:
                # Stay Bad with prob (1 - p_BG), transition Good with prob p_BG
                is_bad = u >= self.p_bg
            else:
                # Transition Bad with prob p_GB, stay Good with prob (1 - p_GB)
                is_bad = u < self.p_gb
            self._state_bad = is_bad

        if is_bad:
            self._cur_bad_run += 1
        elif self._cur_bad_run > 0:
            self._bad_run_lengths.append(self._cur_bad_run)
            self._cur_bad_run = 0
        self._drop_history.append(1 if is_bad else 0)
        return is_bad

    def advance_markov_slot(self, timestamp_s: float) -> bool:
        """Advance the 2-state Markov RNG by one Tx slot without enqueueing a fake placeholder packet.

        Used when an async vision worker has not finished its first frame yet (or on Arm 5 zeroed
        local-only) so all 5 causal arms experience identical Markov state transitions without
        clearing ``in_initial_outage`` or recording synthetic AoI samples. Returns True if Good.
        """
        ts = float(timestamp_s)
        if not math.isfinite(ts):
            raise ValueError(f"timestamp_s must be finite, got {ts}")
        if self._last_send_ts is not None and ts < self._last_send_ts - 1e-9:
            raise ValueError(
                f"Non-monotonic send timestamp {ts:.6f} < previous {self._last_send_ts:.6f}"
            )
        self._last_send_ts = ts
        if self._episode_start_s is None or ts < self._episode_start_s:
            self._episode_start_s = ts
        dropped = self._step_markov_drop()
        self.packets_sent += 1
        if dropped:
            self.packets_dropped += 1
            return False
        return True

    def send(
        self,
        timestamp_s: float,
        payload: Any,
        wire_bytes: Optional[int] = None,
    ) -> bool:
        """Attempt to transmit a sender-framed packet at ``timestamp_s``; returns False if dropped."""
        ts = float(timestamp_s)
        if not math.isfinite(ts):
            raise ValueError(f"timestamp_s must be finite, got {ts}")
        if self._last_send_ts is not None and ts < self._last_send_ts - 1e-9:
            raise ValueError(
                f"Non-monotonic send timestamp {ts:.6f} < previous {self._last_send_ts:.6f}"
            )
        self._last_send_ts = ts
        if self._episode_start_s is None or ts < self._episode_start_s:
            self._episode_start_s = ts

        # Explicit zeroed Arm-5 placeholders advance the Markov slot with 0 wire bytes and never clear outage
        if _is_zero_placeholder_payload(payload):
            dropped = self._step_markov_drop()
            self.packets_sent += 1
            if dropped:
                self.packets_dropped += 1
                return False
            return True

        nbytes = _infer_wire_bytes(payload) if wire_bytes is None else int(wire_bytes)
        if nbytes < 0:
            raise ValueError(f"wire_bytes must be >= 0, got {nbytes}")
        self.tx_wire_bytes_total += nbytes

        dropped = self._step_markov_drop()
        if dropped:
            self.packets_sent += 1
            self.packets_dropped += 1
            return False

        gen_ts, has_explicit_gen = _extract_gen_time_s(payload, ts)
        payload_snap = _snapshot_payload(payload)
        if isinstance(payload_snap, dict) and "sent_timestamp_s" not in payload_snap:
            payload_snap["sent_timestamp_s"] = gen_ts

        seq_id = self.packets_sent
        deliver_time_s = ts + self.comm_latency_s
        self.buffer.append(
            _GEQueuedPacket(
                send_time_s=ts,
                gen_time_s=gen_ts,
                deliver_time_s=deliver_time_s,
                seq_id=seq_id,
                payload=payload_snap,
                has_explicit_gen_ts=has_explicit_gen,
            )
        )
        self._wire_bytes_by_seq[seq_id] = nbytes
        if len(self._wire_bytes_by_seq) > int(self.config.buffer_capacity) + 8:
            min_live_seq = self.buffer[0].seq_id
            for old_seq in list(self._wire_bytes_by_seq.keys()):
                if old_seq < min_live_seq:
                    del self._wire_bytes_by_seq[old_seq]
        self.packets_sent += 1
        return True

    def receive_with_aoi(self, now_s: float) -> ReceiveResult:
        """Retrieve newest packet deliverable at ``now_s`` with true sensor-capture ``AoI(t)`` & ``is_fresh``."""
        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError(f"now_s must be finite, got {now}")
        if self._episode_start_s is None:
            self._episode_start_s = now

        best: Optional[_GEQueuedPacket] = None
        earliest_deliverable: Optional[_GEQueuedPacket] = None
        for pkt in self.buffer:
            if pkt.deliver_time_s <= now + 1e-12:
                if best is None or (pkt.gen_time_s, pkt.seq_id) > (best.gen_time_s, best.seq_id):
                    best = pkt
                if earliest_deliverable is None or pkt.deliver_time_s < earliest_deliverable.deliver_time_s:
                    earliest_deliverable = pkt

        # Retain last delivered packet independently of ring-buffer eviction while newer packets are in-flight
        if best is not None:
            if self._last_delivered_pkt is None or (best.gen_time_s, best.seq_id) > (
                self._last_delivered_pkt.gen_time_s,
                self._last_delivered_pkt.seq_id,
            ):
                self._last_delivered_pkt = best
        elif self._last_delivered_pkt is not None and self._last_delivered_pkt.deliver_time_s <= now + 1e-12:
            best = self._last_delivered_pkt

        if best is None:
            self._initial_outage_s = max(self._initial_outage_s, max(0.0, now - self._episode_start_s))
            return ReceiveResult(
                payload=None,
                aoi_s=None,
                is_fresh=False,
                seq_id=-1,
                sent_timestamp_s=None,
                in_initial_outage=True,
            )

        if self._first_delivery_s is None:
            first_pkt = earliest_deliverable if earliest_deliverable is not None else best
            self._first_delivery_s = float(first_pkt.deliver_time_s)
            self._initial_outage_s = max(0.0, self._first_delivery_s - self._episode_start_s)

        # Gate freshness on newly captured sensor timestamp when present (stale retransmits never reset AoI/freshness!)
        if best.has_explicit_gen_ts:
            is_fresh = best.gen_time_s > self._last_delivered_gen_ts + 1e-12
        else:
            is_fresh = best.seq_id > self._last_delivered_seq

        if is_fresh:
            self.packets_delivered += 1
            self._last_delivered_seq = best.seq_id
            if best.has_explicit_gen_ts:
                self._last_delivered_gen_ts = best.gen_time_s
            self.rx_fresh_wire_bytes_total += int(self._wire_bytes_by_seq.get(best.seq_id, 0))

        aoi_s = max(0.0, now - best.gen_time_s)
        self._aoi_samples_s.append(aoi_s)
        return ReceiveResult(
            payload=_snapshot_payload(best.payload),
            aoi_s=aoi_s,
            is_fresh=is_fresh,
            seq_id=best.seq_id,
            sent_timestamp_s=best.gen_time_s,
            in_initial_outage=False,
        )

    def receive_latest(self, now_s: float) -> Tuple[Optional[Any], Optional[float]]:
        """Drop-in compatible ``(payload, aoi_s)`` receiver matching ``CommunicationChannelBuffer``."""
        res = self.receive_with_aoi(now_s)
        return res.payload, res.aoi_s

    def finalized_bad_runs(self) -> List[int]:
        """Return all observed Bad burst lengths (including an in-progress trailing burst if present)."""
        runs = list(self._bad_run_lengths)
        if self._cur_bad_run > 0:
            runs.append(self._cur_bad_run)
        return runs

    def stats(self) -> Dict[str, Any]:
        drop_rate = (self.packets_dropped / self.packets_sent) if self.packets_sent > 0 else 0.0
        runs = self.finalized_bad_runs()
        mean_burst = float(np.mean(runs)) if runs else 0.0
        max_burst = int(max(runs)) if runs else 0
        if self._aoi_samples_s:
            arr = np.asarray(self._aoi_samples_s, dtype=np.float64)
            p50_aoi = float(np.percentile(arr, 50.0))
            p95_aoi = float(np.percentile(arr, 95.0))
            max_aoi = float(np.max(arr))
            mean_aoi_ms = float(np.mean(arr) * 1000.0)
        else:
            p50_aoi = 0.0
            p95_aoi = 0.0
            max_aoi = 0.0
            mean_aoi_ms = 0.0
        return {
            "condition_id": self.config.resolved_condition_id,
            "l_burst": int(self.config.l_burst),
            "l_burst_mode": self.config.l_burst_mode,
            "target_loss_rate": round(float(self.config.target_loss_rate), 4),
            "p_gb": round(float(self.p_gb), 6),
            "p_bg": round(float(self.p_bg), 6),
            "comm_latency_ms": round(float(self.config.comm_latency_ms), 2),
            "packets_sent": int(self.packets_sent),
            "packets_dropped": int(self.packets_dropped),
            "empirical_drop_rate": round(float(drop_rate), 4),
            "packets_delivered": int(self.packets_delivered),
            "num_bad_bursts": int(len(runs)),
            "mean_bad_burst_len": round(mean_burst, 3),
            "max_bad_burst_len": max_burst,
            "initial_outage_s": round(float(self._initial_outage_s), 4),
            "p50_aoi_s": round(p50_aoi, 4),
            "p95_aoi_s": round(p95_aoi, 4),
            "max_aoi_s": round(max_aoi, 4),
            "mean_aoi_ms": round(mean_aoi_ms, 2),
            "tx_wire_bytes_total": int(self.tx_wire_bytes_total),
            "rx_fresh_wire_bytes_total": int(self.rx_fresh_wire_bytes_total),
        }


def build_gilbert_elliott_sweep_configs(
    burst_lengths: Tuple[int, ...] = GILBERT_ELLIOTT_BURST_LENGTHS,
    target_loss_rate: float = 0.50,
    comm_latency_ms: float = 400.0,
    seed: int = 0,
) -> List[GilbertElliottConfig]:
    """Build standardized ``node_024`` Gilbert-Elliott burst sweep configs."""
    return [
        GilbertElliottConfig(
            l_burst=int(lb),
            target_loss_rate=float(target_loss_rate),
            comm_latency_ms=float(comm_latency_ms),
            seed=int(seed),
        )
        for lb in burst_lengths
    ]


def compute_aoi_effective_sigma(
    sigma_unc: Union[float, np.ndarray, "torch.Tensor"],
    aoi_s: Optional[float],
    tau_grace: float = 0.6,
    beta_aoi: float = 0.22,
    initial_outage_sigma: float = 1.0,
) -> Union[float, np.ndarray, "torch.Tensor"]:
    """Wire-header-only AoI uncertainty inflation for ``ConfidenceGatedFlowGuidance``.

    Reads ONLY wire-header ``aoi_s`` (never channel parameters ``L_burst`` or ``p_GB``):

        sigma_eff(t) = sqrt(sigma_unc^2 + (beta_aoi * max(0, AoI(t) - tau_grace))^2)

    During initial outage (``aoi_s is None``), returns ``max(sigma_unc, initial_outage_sigma)``
    so ``ConfidenceGatedFlowGuidance`` cleanly drives ``lambda_gate -> 0`` until a fresh aerial
    packet arrives.
    """
    if tau_grace < 0.0 or beta_aoi < 0.0:
        raise ValueError(f"tau_grace and beta_aoi must be >= 0, got {tau_grace}, {beta_aoi}")

    if aoi_s is None:
        if torch is not None and isinstance(sigma_unc, torch.Tensor):
            return torch.clamp(sigma_unc, min=float(initial_outage_sigma))
        if isinstance(sigma_unc, np.ndarray):
            return np.maximum(sigma_unc, float(initial_outage_sigma))
        return max(float(sigma_unc), float(initial_outage_sigma))

    aoi_val = float(aoi_s)
    if not math.isfinite(aoi_val) or aoi_val < 0.0:
        raise ValueError(f"aoi_s must be finite and >= 0, got {aoi_s}")

    excess = max(0.0, aoi_val - float(tau_grace))
    aoi_term_sq = (float(beta_aoi) * excess) ** 2

    if torch is not None and isinstance(sigma_unc, torch.Tensor):
        return torch.sqrt(sigma_unc * sigma_unc + aoi_term_sq)
    if isinstance(sigma_unc, np.ndarray):
        return np.sqrt(sigma_unc.astype(np.float64) ** 2 + aoi_term_sq).astype(sigma_unc.dtype)
    s_f = float(sigma_unc)
    return math.sqrt(s_f * s_f + aoi_term_sq)


def compute_aoi_velocity_scale(
    aoi_s: Optional[float],
    tau_grace: float = 0.6,
    decay_span_s: float = 2.5,
    max_reduction: float = 0.65,
) -> float:
    """Smooth wire-header-only velocity contraction while aerial packets are stale/outaged."""
    if decay_span_s <= 0.0 or not (0.0 <= max_reduction < 1.0):
        raise ValueError("Invalid decay_span_s or max_reduction")
    if aoi_s is None:
        return 1.0 - float(max_reduction)
    excess = max(0.0, float(aoi_s) - float(tau_grace))
    red = min(float(max_reduction), max(0.0, excess / float(decay_span_s)))
    return float(1.0 - red)


def run_self_test(num_steps: int = 20000, tx_hz: float = 5.0, seed: int = 42) -> Dict[str, Any]:
    """Verify Markov stationarity (~0.50 loss), burst means (~1/3/5/10), AoI, and bit-exact determinism."""
    _enforce_nice_ge_10()
    dt = 1.0 / float(tx_hz)
    results: Dict[str, Any] = {"num_steps": int(num_steps), "tx_hz": float(tx_hz), "regimes": {}}

    for lb in GILBERT_ELLIOTT_BURST_LENGTHS:
        cfg = GilbertElliottConfig(
            l_burst=lb,
            target_loss_rate=0.50,
            comm_latency_ms=400.0,
            buffer_capacity=64,
            seed=seed,
        )
        ch1 = GilbertElliottChannelBuffer(cfg)
        ch2 = GilbertElliottChannelBuffer(cfg)  # Apples-to-apples identical seed replay check

        fresh_ticks_1 = 0
        for step in range(num_steps):
            t = step * dt
            # Method A: 1,000 B PQ-8 packet; Method B: 50,000 B JPEG packet on identical Markov chain
            ok1 = ch1.send(t, {"wire_bytes": 1000, "step": step}, wire_bytes=1000)
            ok2 = ch2.send(t, {"wire_bytes": 50000, "step": step}, wire_bytes=50000)
            assert ok1 == ok2, f"Determinism/parity failure at L_burst={lb}, step={step}"
            r1 = ch1.receive_with_aoi(t)
            r2 = ch2.receive_with_aoi(t)
            assert r1.is_fresh == r2.is_fresh and r1.aoi_s == r2.aoi_s, "AoI parity mismatch"
            if r1.is_fresh:
                fresh_ticks_1 += 1

        st1 = ch1.stats()
        st2 = ch2.stats()
        assert st1["packets_dropped"] == st2["packets_dropped"]
        assert st1["tx_wire_bytes_total"] == num_steps * 1000
        assert st2["tx_wire_bytes_total"] == num_steps * 50000
        assert st1["rx_fresh_wire_bytes_total"] == fresh_ticks_1 * 1000
        assert st2["rx_fresh_wire_bytes_total"] == fresh_ticks_1 * 50000

        # Stationarity check: 50% +/- 3% over 20k steps
        assert abs(st1["empirical_drop_rate"] - 0.50) <= 0.035, (
            f"L_burst={lb} drop rate {st1['empirical_drop_rate']} drifted from 0.50"
        )
        # Theoretical mean consecutive Bad run length: 1 / p_BG (= 2.0 for i.i.d. 0.50; = L_burst for 3,5,10)
        expected_run = 2.0 if lb == 1 else float(lb)
        rel_err = abs(st1["mean_bad_burst_len"] - expected_run) / expected_run
        assert rel_err <= 0.12, (
            f"L_burst={lb} mean_bad_burst_len={st1['mean_bad_burst_len']} vs expected {expected_run}"
        )
        # AoI sanity: initial outage >= 0.40s (400 ms delay), p95_aoi strictly rises with L_burst
        assert st1["initial_outage_s"] >= 0.40 - 1e-6, f"initial_outage_s too small: {st1['initial_outage_s']}"
        assert st1["p50_aoi_s"] >= 0.40 - 1e-6, f"p50_aoi_s < latency: {st1['p50_aoi_s']}"
        results["regimes"][f"L_burst={lb}"] = {
            **st1,
            "expected_mean_bad_run": expected_run,
            "mean_bad_run_rel_err": round(rel_err, 4),
            "bit_exact_apples_to_apples_parity": True,
        }

    # Verify p95 AoI monotonically increases across L_burst = 1 < 3 < 5 < 10
    p95s = [results["regimes"][f"L_burst={lb}"]["p95_aoi_s"] for lb in GILBERT_ELLIOTT_BURST_LENGTHS]
    assert p95s[0] < p95s[1] < p95s[2] < p95s[3], f"Expected monotonic p95 AoI, got {p95s}"

    # Verify BOTH S_0=0 (immediate Good) and S_0=1 (initial Bad burst -> initial_outage_s > comm_latency)
    saw_bad_init = False
    for probe_seed in range(32):
        ch_init = GilbertElliottChannelBuffer(
            GilbertElliottConfig(l_burst=5, target_loss_rate=0.50, comm_latency_ms=400.0, seed=probe_seed)
        )
        if ch_init._state_bad:
            for step in range(40):
                t = step * dt
                ch_init.send(t, {"wire_bytes": 1000}, wire_bytes=1000)
                ch_init.receive_with_aoi(t)
            st_i = ch_init.stats()
            assert st_i["initial_outage_s"] >= 0.40 + dt - 1e-6, (
                f"Expected initial_outage_s >= {0.40 + dt} when S_0=1, got {st_i['initial_outage_s']}"
            )
            saw_bad_init = True
            break
    assert saw_bad_init, "Failed to sample an initial S_0=1 trajectory"

    # Verify wire-header-only AoI uncertainty-inflation fallback
    s0 = compute_aoi_effective_sigma(0.15, aoi_s=0.40)  # <= tau_grace=0.6 -> unchanged
    s_stale = compute_aoi_effective_sigma(0.15, aoi_s=3.20)  # > 0.60 cutoff
    s_outage = compute_aoi_effective_sigma(0.15, aoi_s=None)  # initial outage -> 1.0
    assert abs(float(s0) - 0.15) < 1e-9
    assert float(s_stale) >= 0.59
    assert abs(float(s_outage) - 1.0) < 1e-9
    assert abs(compute_aoi_velocity_scale(0.40) - 1.0) < 1e-9
    assert abs(compute_aoi_velocity_scale(None) - 0.35) < 1e-9

    # Verify small buffer_capacity eviction never resets in_initial_outage=True while newer packets are in-flight
    ch_evict = GilbertElliottChannelBuffer(
        GilbertElliottConfig(l_burst=1, target_loss_rate=0.0, comm_latency_ms=400.0, buffer_capacity=2, seed=0)
    )
    ch_evict.send(0.0, {"step": 0}, wire_bytes=100)
    r_d0 = ch_evict.receive_with_aoi(0.45)  # pkt 0 delivered
    assert (not r_d0.in_initial_outage) and r_d0.is_fresh and r_d0.seq_id == 0
    # Push 2 new in-flight packets (deliver at 0.90s and 0.95s), evicting pkt 0 from deque(maxlen=2)
    ch_evict.send(0.50, {"step": 1}, wire_bytes=100)
    ch_evict.send(0.55, {"step": 2}, wire_bytes=100)
    r_hold = ch_evict.receive_with_aoi(0.60)
    assert (not r_hold.in_initial_outage) and (not r_hold.is_fresh) and r_hold.seq_id == 0
    assert abs(float(r_hold.aoi_s) - 0.60) < 1e-9

    # Verify poll-cadence-independent initial_outage_s (polling at 5 Hz vs 50 Hz yields identical initial_outage_s)
    outage_vals = []
    for poll_dt in (0.20, 0.02):
        ch_p = GilbertElliottChannelBuffer(
            GilbertElliottConfig(l_burst=5, target_loss_rate=0.50, comm_latency_ms=400.0, seed=1)
        )
        t_cur = 0.0
        next_tx = 0.0
        while t_cur <= 5.0 + 1e-9:
            if t_cur >= next_tx - 1e-9:
                ch_p.send(next_tx, {"t": next_tx}, wire_bytes=100)
                next_tx += 0.20
            ch_p.receive_with_aoi(t_cur)
            t_cur += poll_dt
        outage_vals.append(ch_p.stats()["initial_outage_s"])
    assert abs(outage_vals[0] - outage_vals[1]) < 1e-6, f"Poll-cadence dependent outage: {outage_vals}"

    # Verify stale capture retransmit never resets AoI(t) or double-counts is_fresh / rx_fresh_wire_bytes_total
    ch_stale = GilbertElliottChannelBuffer(
        GilbertElliottConfig(l_burst=1, target_loss_rate=0.0, comm_latency_ms=400.0, seed=0)
    )
    stale_pkt = {"sent_timestamp_s": 0.0, "wire_bytes": 40}
    ch_stale.send(0.0, stale_pkt, wire_bytes=40)
    ch_stale.send(0.20, stale_pkt, wire_bytes=40)
    ch_stale.send(0.40, stale_pkt, wire_bytes=40)
    r_s1 = ch_stale.receive_with_aoi(0.45)  # first arrival of t_cap=0.0
    r_s2 = ch_stale.receive_with_aoi(0.85)  # duplicate retransmit of same t_cap=0.0 delivered at 0.80s
    assert r_s1.is_fresh is True and abs(float(r_s1.aoi_s) - 0.45) < 1e-9
    assert r_s2.is_fresh is False and abs(float(r_s2.aoi_s) - 0.85) < 1e-9
    assert ch_stale.stats()["rx_fresh_wire_bytes_total"] == 40
    assert ch_stale.stats()["packets_delivered"] == 1

    results["p95_aoi_monotonic"] = True
    results["eviction_retention_verified"] = True
    results["poll_cadence_independent_outage_verified"] = True
    results["stale_retransmit_aoi_verified"] = True
    results["aoi_sigma_fallback_verified"] = True
    results["status"] = "PASS"
    return results


def main() -> None:
    _enforce_nice_ge_10()
    parser = argparse.ArgumentParser(description="Gilbert-Elliott Correlated Burst Channel Self-Test (node_024)")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--tx-hz", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = run_self_test(num_steps=args.steps, tx_hz=args.tx_hz, seed=args.seed)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
