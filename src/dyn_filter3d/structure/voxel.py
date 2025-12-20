from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VoxelizationResult:
    """Voxelization output for one frame."""

    voxels: np.ndarray  # (M, 3)
    weights: np.ndarray  # (M,)
    point_to_voxel: np.ndarray  # (N,) local voxel id for each original point
    voxel_keys: np.ndarray  # (M, 3) int voxel coordinates


def voxelize_points(points_xyz: np.ndarray, voxel_size: float) -> VoxelizationResult:
    """Voxelize points to voxels and provide point->voxel mapping.

    Args:
        points_xyz: (N, 3) points in a common frame.
        voxel_size: Voxel edge length in meters.

    Returns:
        VoxelizationResult with voxels, weights, and mapping.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.shape[0] == 0:
        return VoxelizationResult(
            voxels=np.zeros((0, 3), dtype=np.float64),
            weights=np.zeros((0,), dtype=np.float64),
            point_to_voxel=np.zeros((0,), dtype=np.int64),
            voxel_keys=np.zeros((0, 3), dtype=np.int32),
        )

    keys = np.floor(pts / float(voxel_size)).astype(np.int32)  # (N, 3)
    uniq_keys, inv, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )

    counts_f = counts.astype(np.float64)
    sum_x = np.bincount(inv, weights=pts[:, 0], minlength=uniq_keys.shape[0])
    sum_y = np.bincount(inv, weights=pts[:, 1], minlength=uniq_keys.shape[0])
    sum_z = np.bincount(inv, weights=pts[:, 2], minlength=uniq_keys.shape[0])
    voxels = np.stack([sum_x, sum_y, sum_z], axis=1) / counts_f[:, None]

    return VoxelizationResult(
        voxels=voxels.astype(np.float64, copy=False),
        weights=counts_f,
        point_to_voxel=inv.astype(np.int64, copy=False),
        voxel_keys=uniq_keys,
    )
