"""Module 4: Embodiment-Conditioned World Model (UC-WM), ARN, and Confidence-Gated DiT-CFM Policy."""

from dataclasses import dataclass


@dataclass
class ConfidenceGateConfig:
    """Confidence-gated test-time flow guidance parameters."""
    max_guidance_scale: float = 1.5
    uncertainty_cutoff: float = 0.45
    ode_steps: int = 6
    target_control_hz: float = 20.0
