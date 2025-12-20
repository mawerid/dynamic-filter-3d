from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ResidualStats:
    """Summary statistics of NN residuals for one frame."""

    n: int
    mean: float
    median: float
    p90: float
    p95: float
    frac_over: float  # fraction of residuals > over_threshold


def nn_residual_stats(
    src_xyz: np.ndarray,
    ref_xyz: np.ndarray,
    over_threshold: float = 0.20,
    max_dist: float = 2.0,
) -> ResidualStats:
    """Compute NN residual distribution stats from src to reference.

    Args:
        src_xyz: (N,3) points (world).
        ref_xyz: (M,3) points (world).
        over_threshold: threshold (m) for frac_over.
        max_dist: clamp NN distances to this value (m) for robustness.

    Returns:
        ResidualStats.
    """
    src_xyz = np.asarray(src_xyz, dtype=np.float64)
    ref_xyz = np.asarray(ref_xyz, dtype=np.float64)

    if src_xyz.size == 0 or ref_xyz.size == 0:
        return ResidualStats(
            n=int(src_xyz.shape[0]),
            mean=float("nan"),
            median=float("nan"),
            p90=float("nan"),
            p95=float("nan"),
            frac_over=float("nan"),
        )

    tree = cKDTree(ref_xyz)
    dists, _ = tree.query(src_xyz, k=1, workers=-1)
    dists = np.minimum(dists, float(max_dist))

    return ResidualStats(
        n=int(dists.shape[0]),
        mean=float(np.mean(dists)),
        median=float(np.median(dists)),
        p90=float(np.percentile(dists, 90)),
        p95=float(np.percentile(dists, 95)),
        frac_over=float(np.mean(dists > float(over_threshold))),
    )


def flicker_rate(
    prev_xyz: np.ndarray,
    prev_mask: np.ndarray,
    curr_xyz: np.ndarray,
    curr_mask: np.ndarray,
    max_dist: float = 1.0,
) -> float:
    """Compute flicker between consecutive frames via NN label transfer.

    \hat{m}_{t-1} is transferred to frame t by NN in world coordinates.

    Args:
        prev_xyz: (N,3) prev world points.
        prev_mask: (N,) bool dynamic mask for prev.
        curr_xyz: (M,3) current world points.
        curr_mask: (M,) bool dynamic mask for current.
        max_dist: if NN distance is larger than this, treat as "unknown"
                  and exclude from flicker computation (reduces occlusion bias).

    Returns:
        Flicker in [0,1] over "valid" transferred points; NaN if no valid.
    """
    prev_xyz = np.asarray(prev_xyz, dtype=np.float64)
    curr_xyz = np.asarray(curr_xyz, dtype=np.float64)
    prev_mask = np.asarray(prev_mask, dtype=bool)
    curr_mask = np.asarray(curr_mask, dtype=bool)

    if prev_xyz.size == 0 or curr_xyz.size == 0:
        return float("nan")

    tree = cKDTree(prev_xyz)
    dists, idx = tree.query(curr_xyz, k=1, workers=-1)

    valid = dists <= float(max_dist)
    if not np.any(valid):
        return float("nan")

    transferred = prev_mask[idx[valid]]
    mism = transferred != curr_mask[valid]
    return float(np.mean(mism))


@dataclass
class VoxelMapMetrics:
    """Map-level metrics computed on a voxel grid."""

    n_points: int
    voxel_size: float
    n_voxels: int
    occupancy_ratio: float  # n_voxels / potential voxels in bbox (coarse proxy)
    entropy: float  # entropy of voxel point-count distribution
    mean_pts_per_voxel: float
    dispersion_mean: float  # mean distance point->voxel centroid
    dispersion_p90: float


def _voxel_keys(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    """Integer voxel coordinates (N,3) for points."""
    xyz = np.asarray(xyz, dtype=np.float64)
    vs = float(voxel_size)
    return np.floor(xyz / vs).astype(np.int64)


def map_metrics_voxelized(points_xyz: np.ndarray, voxel_size: float) -> VoxelMapMetrics:
    """Compute simple map metrics without ground truth.

    Metrics:
      - entropy of voxel point-count distribution (lower often => crisper, but depends)
      - dispersion of points around their voxel centroid (lower => "sharper" map)
      - occupancy proxy: ratio of occupied voxels to bbox voxel count (very coarse)

    Args:
        points_xyz: (N,3) accumulated map points in world.
        voxel_size: voxel size for evaluation.

    Returns:
        VoxelMapMetrics.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.size == 0:
        return VoxelMapMetrics(
            n_points=0,
            voxel_size=float(voxel_size),
            n_voxels=0,
            occupancy_ratio=float("nan"),
            entropy=float("nan"),
            mean_pts_per_voxel=float("nan"),
            dispersion_mean=float("nan"),
            dispersion_p90=float("nan"),
        )

    keys = _voxel_keys(pts, voxel_size)
    # Unique voxel ids via structured view
    dtype = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    keys_struct = keys.view(dtype).reshape(-1)

    uniq, inv, counts = np.unique(keys_struct, return_inverse=True, return_counts=True)
    n_vox = int(uniq.shape[0])

    # Entropy of counts distribution
    p = counts.astype(np.float64) / float(np.sum(counts))
    entropy = float(-np.sum(p * np.log(p + 1e-12)))

    # Voxel centroids
    sums = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(sums, inv, pts)
    centroids = sums / counts[:, None]

    # Dispersion: distance from points to voxel centroid
    disp = np.linalg.norm(pts - centroids[inv], axis=1)
    dispersion_mean = float(np.mean(disp))
    dispersion_p90 = float(np.percentile(disp, 90))

    # Occupancy proxy (bbox)
    kmin = keys.min(axis=0)
    kmax = keys.max(axis=0)
    bbox_voxels = int(np.prod((kmax - kmin + 1).astype(np.int64)))
    occupancy_ratio = float(n_vox / max(1, bbox_voxels))

    return VoxelMapMetrics(
        n_points=int(pts.shape[0]),
        voxel_size=float(voxel_size),
        n_voxels=n_vox,
        occupancy_ratio=occupancy_ratio,
        entropy=entropy,
        mean_pts_per_voxel=float(np.mean(counts)),
        dispersion_mean=dispersion_mean,
        dispersion_p90=dispersion_p90,
    )


class MapAccumulator:
    """Accumulate recent points within a sliding time window."""

    def __init__(self, window_sec: float, max_points: int = 2_000_000) -> None:
        self._window_sec = float(window_sec)
        self._max_points = int(max_points)
        self._buf: deque[tuple[float, np.ndarray]] = deque()
        self._n_points = 0

    def add(self, t_sec: float, xyz: np.ndarray) -> None:
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.size == 0:
            return
        self._buf.append((float(t_sec), xyz))
        self._n_points += int(xyz.shape[0])
        self._prune(float(t_sec))

    def _prune(self, t_now: float) -> None:
        # Time-based prune
        t_min = t_now - self._window_sec
        while self._buf and self._buf[0][0] < t_min:
            _, old = self._buf.popleft()
            self._n_points -= int(old.shape[0])

        # Hard cap by total points to avoid memory blow-ups
        while self._buf and self._n_points > self._max_points:
            _, old = self._buf.popleft()
            self._n_points -= int(old.shape[0])

    def points(self) -> np.ndarray:
        if not self._buf:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack([x for _, x in self._buf])

    def compute_metrics(self, voxel_size: float) -> VoxelMapMetrics:
        return map_metrics_voxelized(self.points(), voxel_size=voxel_size)
