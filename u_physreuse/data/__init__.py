"""U-PhysReuse Data Infrastructure: paired cross-view loaders, real dataset adapters, and leak-free splits."""

from u_physreuse.data.dataset_loader import (
    ALIGNMENT_FEATURE_KEYS,
    CrossViewPatchDataset,
    CrossViewPatchSample,
    DatasetDiscoveryStatus,
    FortinAdapter,
    GA3TAdapter,
    LeakFreeSplitConfig,
    SyntheticTrapAdapter,
    assert_zero_data_leakage,
    compute_view_angle_deg,
    discover_real_datasets,
    load_embodiment_split_map,
    project_world_point_to_image,
    samples_to_alignment_batch,
    split_dataset_leak_free,
)

__all__ = [
    "ALIGNMENT_FEATURE_KEYS",
    "CrossViewPatchDataset",
    "CrossViewPatchSample",
    "DatasetDiscoveryStatus",
    "FortinAdapter",
    "GA3TAdapter",
    "LeakFreeSplitConfig",
    "SyntheticTrapAdapter",
    "assert_zero_data_leakage",
    "compute_view_angle_deg",
    "discover_real_datasets",
    "load_embodiment_split_map",
    "project_world_point_to_image",
    "samples_to_alignment_batch",
    "split_dataset_leak_free",
]
