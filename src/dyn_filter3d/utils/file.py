from pathlib import Path

import numpy as np
import pandas as pd
from pypcd4.pypcd4 import PointCloud


def read_pcd_xyz(path: Path) -> np.ndarray:
    """Read .pcd point cloud and return Nx3 float64 array.

    Args:
        path: Path to .pcd file.

    Returns:
        (N, 3) array of points.
    """
    pcd = PointCloud.from_path(str(path))
    pts = np.vstack((pcd.pc_data["x"], pcd.pc_data["y"], pcd.pc_data["z"])).T
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return pts.astype(np.float64, copy=False)


def load_dataset(root: Path) -> tuple[list[Path], pd.DataFrame]:
    """Load scan file paths and poses table.

    Expected structure:
        root/
          scans/*.pcd
          poses.csv  # ts,px,py,pz,qx,qy,qz,qw

    Args:
        root: Dataset root directory.

    Returns:
        scan_paths: Sorted list of .pcd file paths.
        poses: DataFrame with required columns.

    Raises:
        FileNotFoundError: If structure is missing.
        ValueError: If columns mismatch or sizes mismatch.
    """
    scans_dir = root / "scans"
    poses_path = root / "poses.csv"

    if not scans_dir.is_dir():
        raise FileNotFoundError(f"Missing scans dir: {scans_dir}")
    if not poses_path.is_file():
        raise FileNotFoundError(f"Missing poses.csv: {poses_path}")

    scan_paths = sorted(scans_dir.glob("*.pcd"))
    if not scan_paths:
        raise FileNotFoundError(f"No .pcd files found in: {scans_dir}")

    poses = pd.read_csv(poses_path)
    poses["ts"] = poses["# ts"]
    poses = poses.drop(columns=["# ts"])
    expected_cols = ["ts", "px", "py", "pz", "qx", "qy", "qz", "qw"]
    for col in expected_cols:
        if col not in poses.columns:
            raise ValueError(
                f"poses.csv must contain '{col}', got: {list(poses.columns)}"
            )

    if len(poses) != len(scan_paths):
        raise ValueError(
            f"Mismatch: poses rows={len(poses)} vs scans={len(scan_paths)}. "
            "Assuming 1 pose per scan in the same order."
        )

    return scan_paths, poses
