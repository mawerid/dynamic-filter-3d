import numpy as np
from scipy.spatial import cKDTree


def compute_residual_candidates(
    curr_world: np.ndarray,
    prev_world: np.ndarray,
    curr_range: np.ndarray,
    tau0: float,
    tau_k: float,
    max_nn_dist: float = 2.0,
) -> np.ndarray:
    """Return candidate mask for current points based on NN residual to prev frame.

    Args:
        curr_world: (N,3) current points in world frame (after ground removal).
        prev_world: (M,3) prev points in world frame (after ground removal).
        curr_range: (N,) range for each current point (meters), usually in sensor frame.
        tau0: base threshold in meters.
        tau_k: range-dependent slope: tau = tau0 + tau_k * range.
        max_nn_dist: clamp NN distance; if larger -> treat as candidate.

    Returns:
        mask: (N,) bool, True = candidate dynamic.
    """
    if curr_world.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    if prev_world.shape[0] == 0:
        return np.ones((curr_world.shape[0],), dtype=bool)

    tree = cKDTree(prev_world)
    dists, _ = tree.query(curr_world, k=1, workers=-1)

    tau = tau0 + tau_k * curr_range
    dists = np.minimum(dists, max_nn_dist)

    return dists > tau
