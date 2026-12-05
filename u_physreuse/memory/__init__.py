"""Module 3: Online proprioceptive dynamics encoder & 296-byte FP16 cross-embodiment experience memory."""

import numpy as np

# Exact 296-byte FP16 tuple layout:
# z_phys (96) + mu (16) + phi_hat (32) + y_phys (4) = 148 float16 values = 296 bytes
EXPERIENCE_DTYPE = np.dtype([
    ("z_phys", np.float16, (96,)),
    ("mu", np.float16, (16,)),
    ("phi_hat", np.float16, (32,)),
    ("y_phys", np.float16, (4,)),  # [slip, M_z, M_p, I_fail]
])
assert EXPERIENCE_DTYPE.itemsize == 296, f"Expected 296B record, got {EXPERIENCE_DTYPE.itemsize}B"


class CrossEmbodimentMemory:
    """Dual-tier (long-term shared + local episodic) 296-byte FP16 physical experience memory."""

    def __init__(self, long_term_capacity: int = 50_000, episodic_capacity: int = 5_000) -> None:
        self.long_term = np.zeros(long_term_capacity, dtype=EXPERIENCE_DTYPE)
        self.episodic = np.zeros(episodic_capacity, dtype=EXPERIENCE_DTYPE)
        self.long_term_count = 0
        self.episodic_count = 0

    def memory_footprint_mb(self) -> dict:
        return {
            "record_bytes": EXPERIENCE_DTYPE.itemsize,
            "long_term_mb": round(self.long_term.nbytes / (1024 * 1024), 2),
            "episodic_mb": round(self.episodic.nbytes / (1024 * 1024), 2),
        }

    def add_episodic(self, z_phys: np.ndarray, mu: np.ndarray, phi_hat: np.ndarray, y_phys: np.ndarray) -> None:
        idx = self.episodic_count % len(self.episodic)
        self.episodic[idx]["z_phys"] = np.asarray(z_phys, dtype=np.float16)
        self.episodic[idx]["mu"] = np.asarray(mu, dtype=np.float16)
        self.episodic[idx]["phi_hat"] = np.asarray(phi_hat, dtype=np.float16)
        self.episodic[idx]["y_phys"] = np.asarray(y_phys, dtype=np.float16)
        self.episodic_count += 1
