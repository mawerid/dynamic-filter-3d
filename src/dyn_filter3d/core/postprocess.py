import numpy as np


def filter_clusters_by_bbox(
    voxels: np.ndarray,
    labels: np.ndarray,
    min_xy: float = 0.10,
    max_xy: float = 1.20,
    min_z: float = 0.20,
    max_z: float = 2.50,
) -> set[int]:
    """Return cluster ids that pass bbox size constraints."""
    good: set[int] = set()
    for cid in sorted(set(labels.tolist()) - {-1}):
        idx = np.where(labels == cid)[0]
        if idx.size < 2:
            continue
        pts = voxels[idx]
        mn = pts.min(axis=0)
        mx = pts.max(axis=0)
        size = mx - mn  # (dx,dy,dz)

        # human-ish constraints
        xy_ok = (size[0] >= min_xy or size[1] >= min_xy) and (
            size[0] <= max_xy and size[1] <= max_xy
        )
        z_ok = (size[2] >= min_z) and (size[2] <= max_z)

        if xy_ok and z_ok:
            good.add(cid)
    return good
