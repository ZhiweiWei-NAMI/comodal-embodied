"""Module 1: Frozen mid-layer (55%-75% depth) extraction & 3D-anchor regional sparse pooling."""

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class AnchorRegionToken:
    """Single 3D-anchored sparse physical patch token."""
    anchor_xyz: Tuple[float, float, float]
    radius_m: float
    descriptor: np.ndarray  # shape (D,)
    source_modality: str
    oracle_semantic: str = "unknown"
