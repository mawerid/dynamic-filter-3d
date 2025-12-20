from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Transform:
    """Rigid transform SE(3): rotation (SciPy Rotation) + translation.

    Attributes:
        rot: Rotation (scipy.spatial.transform.Rotation), scalar-last quaternion
        convention.
        t: Translation vector (3,) in meters.
    """

    rot: Rotation
    t: np.ndarray  # shape (3,)

    @staticmethod
    def from_xyz_quat(
        xyz: Iterable[float],
        quat_xyzw: Iterable[float],
    ) -> Transform:
        """Build Transform from translation and quaternion (x, y, z, w).

        Args:
            xyz: Translation (px, py, pz).
            quat_xyzw: Quaternion (qx, qy, qz, qw), scalar-last.

        Returns:
            Transform transform.
        """
        t = np.asarray(list(xyz), dtype=np.float64).reshape(3)
        q = np.asarray(list(quat_xyzw), dtype=np.float64).reshape(4)
        rot = Rotation.from_quat(q)  # SciPy expects (x, y, z, w)
        return Transform(rot=rot, t=t)

    def as_matrix(self) -> np.ndarray:
        """Return 4x4 homogeneous matrix."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.rot.as_matrix()
        T[:3, 3] = self.t
        return T

    def inv(self) -> Transform:
        """Return inverse transform."""
        rot_inv = self.rot.inv()
        t_inv = rot_inv.apply(-self.t)
        return Transform(rot=rot_inv, t=t_inv)

    def __matmul__(self, other: Transform) -> Transform:
        """Compose transforms: (self @ other)(x) = self(other(x))."""
        rot = self.rot * other.rot
        t = self.rot.apply(other.t) + self.t
        return Transform(rot=rot, t=t)

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        """Apply transform to Nx3 points.

        Args:
            pts: (N, 3) points.

        Returns:
            (N, 3) transformed points.
        """
        p = np.asarray(pts, dtype=np.float64)
        return self.rot.apply(p) + self.t
