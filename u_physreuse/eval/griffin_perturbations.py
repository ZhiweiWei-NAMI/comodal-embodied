"""Griffin (AAAI 2026) Aerial-Ground Perturbation Wrapper & Closed-Loop Metrics Aggregator.

Implements Sections 3.2 & 5.4 of the U-PhysReuse execution plan:
- Altitude regimes: fixed 25 / 40 / 55 m, random 20-60 m, and SC2I 12-20 m
- Communication latency ring buffer (0-400 ms) + packet drop (0-50%)
- Aerial-ground pose translation (0-2.5 m) & rotation (0-5 deg) noise injection
- Unified closed-loop metric aggregator: SR / Autonomy %, MDBI, catastrophic failure %,
  energy M_p, peak slip, peak M_z, and 5-Arm Delta_causal
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from u_physreuse.eval import FIVE_ARM_CAUSAL_PROTOCOL

GRIFFIN_ALTITUDE_BUCKETS_M: Tuple[float, ...] = (25.0, 40.0, 55.0)
GRIFFIN_LATENCIES_MS: Tuple[float, ...] = (0.0, 100.0, 200.0, 400.0)
GRIFFIN_DROP_RATES: Tuple[float, ...] = (0.0, 0.15, 0.30, 0.50)
GRIFFIN_TRANS_NOISE_M: Tuple[float, ...] = (0.0, 0.5, 1.5, 2.5)
GRIFFIN_ROT_NOISE_DEG: Tuple[float, ...] = (0.0, 1.0, 3.0, 5.0)


@dataclass
class GriffinPerturbationConfig:
    """Configuration for standardized Griffin aerial-ground communication & pose perturbations."""

    condition_id: str = "nominal"
    altitude_mode: str = "fixed"  # "fixed" | "random_20_60" | "sc2i_12_20"
    altitude_m: float = 35.0
    comm_latency_ms: float = 0.0
    packet_drop_rate: float = 0.0
    pose_trans_noise_m: float = 0.0
    pose_rot_noise_deg: float = 0.0
    buffer_capacity: int = 128
    seed: int = 0

    def __post_init__(self) -> None:
        if self.altitude_mode not in ("fixed", "random_20_60", "sc2i_12_20"):
            raise ValueError(f"Invalid altitude_mode: {self.altitude_mode}")
        if not (0.0 <= self.comm_latency_ms <= 1000.0):
            raise ValueError(f"comm_latency_ms out of range [0, 1000]: {self.comm_latency_ms}")
        if not (0.0 <= self.packet_drop_rate <= 1.0):
            raise ValueError(f"packet_drop_rate must be in [0, 1], got {self.packet_drop_rate}")
        if self.pose_trans_noise_m < 0.0 or self.pose_rot_noise_deg < 0.0:
            raise ValueError("pose_trans_noise_m and pose_rot_noise_deg must be non-negative")
        if self.buffer_capacity < 1:
            raise ValueError("buffer_capacity must be >= 1")


@dataclass
class _QueuedPacket:
    send_time_s: float
    deliver_time_s: float
    seq_id: int
    payload: Any


def _snapshot_payload(payload: Any, _memo: Optional[Dict[int, Any]] = None) -> Any:
    """Return a cycle-safe, independent deep snapshot of mutable payloads (arrays, dicts, lists, tensors, etc.)."""
    if isinstance(payload, (int, float, str, bytes, bool, type(None))):
        return payload

    memo: Dict[int, Any] = {} if _memo is None else _memo
    obj_id = id(payload)
    if obj_id in memo:
        return memo[obj_id]
    # Keep temporary objects (e.g. structured-array field views) alive for the entire
    # snapshot so Python never reuses an id() stored in `memo` (matching copy._keep_alive).
    memo.setdefault(id(memo), []).append(payload)

    if isinstance(payload, np.ndarray):
        if payload.dtype == object:
            out_arr = np.empty_like(payload, dtype=object)
            memo[obj_id] = out_arr
            for idx in np.ndindex(payload.shape):
                out_arr[idx] = _snapshot_payload(payload[idx], memo)
            return out_arr
        if payload.dtype.hasobject and payload.dtype.names:
            out_arr = np.empty_like(payload)
            memo[obj_id] = out_arr
            for name in payload.dtype.names:
                out_arr[name] = _snapshot_payload(payload[name], memo)
            return out_arr
        out_arr = payload.copy()
        memo[obj_id] = out_arr
        return out_arr

    if isinstance(payload, dict):
        out_dict: Dict[Any, Any] = {}
        memo[obj_id] = out_dict
        for k, v in payload.items():
            out_dict[_snapshot_payload(k, memo)] = _snapshot_payload(v, memo)
        return out_dict

    if isinstance(payload, list):
        out_list: List[Any] = []
        memo[obj_id] = out_list
        for v in payload:
            out_list.append(_snapshot_payload(v, memo))
        return out_list

    if isinstance(payload, tuple):
        items = [_snapshot_payload(v, memo) for v in payload]
        if obj_id in memo:
            return memo[obj_id]
        out_tuple = tuple(items)
        memo[obj_id] = out_tuple
        return out_tuple

    if isinstance(payload, set):
        out_set: set = set()
        memo[obj_id] = out_set
        for v in payload:
            out_set.add(_snapshot_payload(v, memo))
        return out_set

    if hasattr(payload, "detach") and hasattr(payload, "clone") and callable(payload.clone):
        out_tensor = payload.detach().clone()
        memo[obj_id] = out_tensor
        return out_tensor

    out_other = copy.deepcopy(payload, memo)
    memo[obj_id] = out_other
    return out_other


class CommunicationChannelBuffer:
    """Ring-buffered delayed & lossy aerial-ground telemetry channel (0-400 ms, 0-50% drop)."""

    def __init__(
        self,
        comm_latency_ms: float = 0.0,
        packet_drop_rate: float = 0.0,
        buffer_capacity: int = 128,
        seed: int = 0,
    ) -> None:
        self.comm_latency_s = float(comm_latency_ms) / 1000.0
        self.packet_drop_rate = float(packet_drop_rate)
        self.buffer: Deque[_QueuedPacket] = deque(maxlen=buffer_capacity)
        self.rng = np.random.default_rng(seed)

        self.packets_sent = 0
        self.packets_dropped = 0
        self.packets_delivered = 0
        self._last_delivered_seq = -1
        self._age_samples_ms: List[float] = []

    def send(self, timestamp_s: float, payload: Any) -> bool:
        """Attempt to transmit a packet at `timestamp_s`; returns False if dropped."""
        ts = float(timestamp_s)
        if not math.isfinite(ts):
            raise ValueError(f"timestamp_s must be finite, got {ts}")

        if self.packet_drop_rate > 0.0 and float(self.rng.random()) < self.packet_drop_rate:
            self.packets_sent += 1
            self.packets_dropped += 1
            return False

        # Snapshot payload before mutating packet counters or ring buffer so failures leave state clean.
        payload_snap = _snapshot_payload(payload)
        seq_id = self.packets_sent
        deliver_time_s = ts + self.comm_latency_s
        self.buffer.append(
            _QueuedPacket(
                send_time_s=ts,
                deliver_time_s=deliver_time_s,
                seq_id=seq_id,
                payload=payload_snap,
            )
        )
        self.packets_sent += 1
        return True

    def receive_latest(self, now_s: float) -> Tuple[Optional[Any], Optional[float]]:
        """Return `(payload, age_s)` for the newest packet with `deliver_time_s <= now_s`, or `(None, None)`."""
        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError(f"now_s must be finite, got {now}")
        best: Optional[_QueuedPacket] = None
        for pkt in self.buffer:
            if pkt.deliver_time_s <= now:
                if best is None or pkt.seq_id > best.seq_id:
                    best = pkt

        if best is None:
            return None, None

        if best.seq_id > self._last_delivered_seq:
            self.packets_delivered += 1
            self._last_delivered_seq = best.seq_id

        age_s = max(0.0, now - best.send_time_s)
        self._age_samples_ms.append(age_s * 1000.0)
        return _snapshot_payload(best.payload), age_s

    def stats(self) -> Dict[str, Any]:
        drop_rate = (self.packets_dropped / self.packets_sent) if self.packets_sent > 0 else 0.0
        mean_age = float(np.mean(self._age_samples_ms)) if self._age_samples_ms else 0.0
        return {
            "packets_sent": self.packets_sent,
            "packets_dropped": self.packets_dropped,
            "empirical_drop_rate": round(drop_rate, 4),
            "packets_delivered": self.packets_delivered,
            "mean_age_ms": round(mean_age, 2),
        }


class GriffinPerturbationWrapper:
    """Applies standardized Griffin altitude, latency, packet drop, and pose noise to aerial-ground packets."""

    def __init__(self, config: GriffinPerturbationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.channel = CommunicationChannelBuffer(
            comm_latency_ms=config.comm_latency_ms,
            packet_drop_rate=config.packet_drop_rate,
            buffer_capacity=config.buffer_capacity,
            seed=config.seed + 101,
        )

    def sample_altitude_m(self) -> float:
        if self.config.altitude_mode == "fixed":
            return float(self.config.altitude_m)
        if self.config.altitude_mode == "random_20_60":
            return float(self.rng.uniform(20.0, 60.0))
        return float(self.rng.uniform(12.0, 20.0))

    def perturb_anchors(
        self,
        anchor_xyz: np.ndarray,
        robot_origin_xy: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """Apply bounded/Gaussian translation (m) and yaw/tilt rotation (deg) localization noise."""
        pts = np.asarray(anchor_xyz, dtype=np.float32).copy()
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 3)

        if self.config.pose_rot_noise_deg > 0.0:
            dyaw = math.radians(float(self.rng.normal(0.0, self.config.pose_rot_noise_deg / 2.0)))
            dyaw = float(np.clip(dyaw, -math.radians(self.config.pose_rot_noise_deg), math.radians(self.config.pose_rot_noise_deg)))
            c, s = math.cos(dyaw), math.sin(dyaw)
            ox, oy = robot_origin_xy if robot_origin_xy is not None else (0.0, 0.0)
            rel_x = pts[:, 0] - ox
            rel_y = pts[:, 1] - oy
            pts[:, 0] = ox + (c * rel_x - s * rel_y)
            pts[:, 1] = oy + (s * rel_x + c * rel_y)

        if self.config.pose_trans_noise_m > 0.0:
            # Sample frame-level localization offset with magnitude <= pose_trans_noise_m
            sigma = self.config.pose_trans_noise_m / math.sqrt(2.0)
            offset_xy = self.rng.normal(0.0, sigma, size=2).astype(np.float32)
            norm = float(np.linalg.norm(offset_xy))
            if norm > self.config.pose_trans_noise_m:
                offset_xy = offset_xy * (self.config.pose_trans_noise_m / norm)
            pts[:, 0] += offset_xy[0]
            pts[:, 1] += offset_xy[1]

        return pts[0] if single else pts

    def send_aerial_packet(
        self,
        timestamp_s: float,
        anchor_xyz: np.ndarray,
        payload: Dict[str, Any],
        robot_origin_xy: Optional[Tuple[float, float]] = None,
    ) -> bool:
        """Perturb 3D anchors with pose noise and push packet into delayed/lossy channel buffer."""
        noisy_anchors = self.perturb_anchors(anchor_xyz, robot_origin_xy=robot_origin_xy)
        packet = dict(payload)
        packet["anchor_xyz"] = noisy_anchors
        packet["uav_altitude_m"] = self.sample_altitude_m()
        packet["sent_timestamp_s"] = float(timestamp_s)
        return self.channel.send(timestamp_s=timestamp_s, payload=packet)

    def receive_latest_packet(self, now_s: float) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
        """Retrieve latest packet deliverable at `now_s` plus staleness age in seconds."""
        return self.channel.receive_latest(now_s=now_s)

    def channel_stats(self) -> Dict[str, Any]:
        return self.channel.stats()


def build_griffin_perturbation_matrix(seed: int = 0) -> List[GriffinPerturbationConfig]:
    """Build standardized Griffin (AAAI 2026) sweep matrix matching scene_100x100_traps.yaml."""
    configs: List[GriffinPerturbationConfig] = [
        GriffinPerturbationConfig(condition_id="nominal_35m", altitude_mode="fixed", altitude_m=35.0, seed=seed)
    ]
    for alt in GRIFFIN_ALTITUDE_BUCKETS_M:
        configs.append(
            GriffinPerturbationConfig(
                condition_id=f"alt_{int(alt)}m",
                altitude_mode="fixed",
                altitude_m=alt,
                seed=seed + int(alt),
            )
        )
    configs.append(
        GriffinPerturbationConfig(
            condition_id="alt_random_20_60m",
            altitude_mode="random_20_60",
            altitude_m=40.0,
            seed=seed + 60,
        )
    )
    for lat in GRIFFIN_LATENCIES_MS:
        if lat == 0.0:
            continue
        configs.append(
            GriffinPerturbationConfig(
                condition_id=f"latency_{int(lat)}ms",
                comm_latency_ms=lat,
                seed=seed + int(lat),
            )
        )
    for drop in GRIFFIN_DROP_RATES:
        if drop == 0.0:
            continue
        configs.append(
            GriffinPerturbationConfig(
                condition_id=f"drop_{int(round(drop * 100))}pct",
                packet_drop_rate=drop,
                seed=seed + int(round(drop * 100)),
            )
        )
    for trans, rot in zip(GRIFFIN_TRANS_NOISE_M, GRIFFIN_ROT_NOISE_DEG):
        if trans == 0.0 and rot == 0.0:
            continue
        configs.append(
            GriffinPerturbationConfig(
                condition_id=f"pose_noise_{trans:.1f}m_{rot:.0f}deg",
                pose_trans_noise_m=trans,
                pose_rot_noise_deg=rot,
                seed=seed + int(round(trans * 10 + rot)),
            )
        )
    return configs


@dataclass
class EpisodeTelemetry:
    """Unified closed-loop episode record for U-PhysReuse evaluation."""

    episode_id: str
    condition_id: str
    embodiment_id: str
    seed: int
    success: bool
    autonomous_distance_m: float
    total_distance_m: float
    num_interventions: int
    catastrophic_failure: bool
    energy_mp: float
    peak_slip: float
    peak_mz: float
    causal_arm: Optional[str] = None


class ClosedLoopMetricsAggregator:
    """Aggregates SR/Autonomy %, MDBI, catastrophic failure %, M_p, peak slip/M_z, and Delta_causal."""

    def __init__(self) -> None:
        self.episodes: List[EpisodeTelemetry] = []

    def add_episode(self, ep: EpisodeTelemetry) -> None:
        if ep.causal_arm is not None and ep.causal_arm not in FIVE_ARM_CAUSAL_PROTOCOL:
            raise ValueError(f"Unknown causal_arm '{ep.causal_arm}'; expected one of {FIVE_ARM_CAUSAL_PROTOCOL}")
        self.episodes.append(ep)

    def add_episodes(self, eps: Sequence[EpisodeTelemetry]) -> None:
        for ep in eps:
            self.add_episode(ep)

    @staticmethod
    def summarize_group(eps: Sequence[EpisodeTelemetry]) -> Dict[str, Any]:
        if not eps:
            return {"count": 0}
        n = len(eps)
        sr_vals = np.array([1.0 if e.success else 0.0 for e in eps], dtype=np.float64)
        auto_dist = float(sum(e.autonomous_distance_m for e in eps))
        tot_dist = float(sum(max(e.total_distance_m, 1e-6) for e in eps))
        total_int = int(sum(max(e.num_interventions, 0) for e in eps))
        cat_vals = np.array([1.0 if e.catastrophic_failure else 0.0 for e in eps], dtype=np.float64)
        mp_vals = np.array([e.energy_mp for e in eps], dtype=np.float64)
        slip_vals = np.array([e.peak_slip for e in eps], dtype=np.float64)
        mz_vals = np.array([e.peak_mz for e in eps], dtype=np.float64)

        mdbi: Optional[float] = round(auto_dist / float(total_int), 2) if total_int > 0 else None
        return {
            "count": n,
            "sr_pct": round(float(np.mean(sr_vals) * 100.0), 2),
            "autonomy_pct": round((auto_dist / max(tot_dist, 1e-6)) * 100.0, 2),
            "autonomous_distance_m": round(auto_dist, 2),
            "mdbi_m": mdbi,
            "total_interventions": total_int,
            "zero_interventions": total_int == 0,
            "catastrophic_failure_pct": round(float(np.mean(cat_vals) * 100.0), 2),
            "energy_mp_mean": round(float(np.mean(mp_vals)), 4),
            "energy_mp_std": round(float(np.std(mp_vals)), 4),
            "peak_slip_mean": round(float(np.mean(slip_vals)), 4),
            "peak_slip_max": round(float(np.max(slip_vals)), 4),
            "peak_mz_mean": round(float(np.mean(mz_vals)), 4),
            "peak_mz_max": round(float(np.max(mz_vals)), 4),
        }

    def summarize(self) -> Dict[str, Any]:
        """Compute overall, per-condition, per-embodiment, and per-causal-arm summaries + Delta_causal."""
        overall = self.summarize_group(self.episodes)

        by_condition: Dict[str, Any] = {}
        for cond in sorted({e.condition_id for e in self.episodes}):
            by_condition[cond] = self.summarize_group([e for e in self.episodes if e.condition_id == cond])

        by_embodiment: Dict[str, Any] = {}
        for emb in sorted({e.embodiment_id for e in self.episodes}):
            by_embodiment[emb] = self.summarize_group([e for e in self.episodes if e.embodiment_id == emb])

        by_arm: Dict[str, Any] = {}
        arm_episodes: Dict[str, List[EpisodeTelemetry]] = {}
        for arm in FIVE_ARM_CAUSAL_PROTOCOL:
            arm_eps = [e for e in self.episodes if e.causal_arm == arm]
            if arm_eps:
                arm_episodes[arm] = arm_eps
                by_arm[arm] = self.summarize_group(arm_eps)

        delta_causal_pp: Optional[float] = None
        arm2_key = FIVE_ARM_CAUSAL_PROTOCOL[1]
        arm3_key = FIVE_ARM_CAUSAL_PROTOCOL[2]
        if arm2_key in arm_episodes and arm3_key in arm_episodes:
            arm2_eps = arm_episodes[arm2_key]
            arm3_eps = arm_episodes[arm3_key]
            s2 = sum(1 for e in arm2_eps if e.success)
            s3 = sum(1 for e in arm3_eps if e.success)
            delta_causal_pp = round(100.0 * (s2 / len(arm2_eps) - s3 / len(arm3_eps)), 2)

        return {
            "overall": overall,
            "by_condition": by_condition,
            "by_embodiment": by_embodiment,
            "by_causal_arm": by_arm,
            "delta_causal_pp": delta_causal_pp,
        }
