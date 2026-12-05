"""Module 2: Physics-Anchored FFM alignment, FCF PQ-8 discrete codebook, and bandwidth ledger."""

from dataclasses import dataclass


@dataclass
class BandwidthLedger:
    """Exact per-frame communication payload accounting (target: 1.00 - 6.88 KB/frame @ 5 Hz)."""
    num_regions: int = 64
    latent_dim: int = 96
    pq_subspaces: int = 8
    pq_bits_per_subspace: int = 10
    anchor_metadata_bytes: int = 10  # 3x float16 xyz (6B) + float16 radius (2B) + uint16 flags (2B)
    broadcast_hz: float = 5.0

    def int8_payload_bytes(self) -> int:
        return self.num_regions * (self.latent_dim + self.anchor_metadata_bytes)

    def pq8_payload_bytes(self) -> int:
        code_bytes = (self.pq_subspaces * self.pq_bits_per_subspace + 7) // 8
        return self.num_regions * (code_bytes + self.anchor_metadata_bytes)

    def summary(self) -> dict:
        int8_b = self.int8_payload_bytes()
        pq8_b = self.pq8_payload_bytes()
        return {
            "num_regions": self.num_regions,
            "int8_kb_per_frame": round(int8_b / 1024.0, 2),
            "int8_kbps_at_5hz": round(int8_b * 8.0 * self.broadcast_hz / 1000.0, 1),
            "pq8_kb_per_frame": round(pq8_b / 1024.0, 2),
            "pq8_kbps_at_5hz": round(pq8_b * 8.0 * self.broadcast_hz / 1000.0, 1),
        }
