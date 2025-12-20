import numpy as np


def filter_clusters_by_bbox(
    world_points: np.ndarray,
    dynamic_mask: np.ndarray,
    cluster_eps: float = 0.30,
    cluster_min_samples: int = 3,
    drop_noise: bool = True,
    min_xy: float = 0.10,
    max_xy: float = 1.20,
    min_z: float = 0.20,
    max_z: float = 2.50,
) -> np.ndarray:
    """Return updated dynamic mask after filtering clusters by bbox size."""
    """Filter dyn_mask by bbox constraints, AFTER expansion.

    Steps:
      - take dyn points in current frame
      - split into components via DBSCAN in XYZ
      - keep only components whose bbox sizes satisfy bbox thresholds
    """

    wp = np.asarray(world_points, dtype=np.float64)
    mask = np.asarray(dynamic_mask, dtype=bool)

    if wp.shape[0] == 0 or not np.any(mask):
        return mask

    dyn_idx = np.flatnonzero(mask)
    pts = wp[dyn_idx]
    if pts.shape[0] < max(3, cluster_min_samples):
        return mask if not drop_noise else np.zeros_like(mask)

    try:
        from sklearn.cluster import DBSCAN
    except ImportError:
        # Если sklearn нет — bbox-фильтр по компонентам невозможен.
        # В этом случае просто возвращаем как есть, чтобы не ломать пайплайн.
        return mask

    comp_labels = DBSCAN(
        eps=float(cluster_eps),
        min_samples=int(cluster_min_samples),
        n_jobs=-1,
    ).fit_predict(pts)

    keep_local = np.zeros((pts.shape[0],), dtype=bool)

    for cid in sorted(set(comp_labels.tolist())):
        idx_local = np.where(comp_labels == cid)[0]
        if idx_local.size == 0:
            continue

        if cid == -1:
            if not drop_noise:
                keep_local[idx_local] = True
            continue

        comp = pts[idx_local]
        mn = comp.min(axis=0)
        mx = comp.max(axis=0)
        size = mx - mn  # dx, dy, dz

        # bbox constraints (same semantics as before)
        dx, dy, dz = float(size[0]), float(size[1]), float(size[2])

        xy_ok = (dx >= min_xy or dy >= min_xy) and (dx <= max_xy and dy <= max_xy)
        z_ok = (dz >= min_z) and (dz <= max_z)

        if xy_ok and z_ok:
            keep_local[idx_local] = True

    new_mask = np.zeros_like(mask)
    new_mask[dyn_idx[keep_local]] = True
    return new_mask
