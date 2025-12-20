from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from dyn_filter3d.core.clustering import ClusterConfig, Clusterer
from dyn_filter3d.core.postprocess import filter_clusters_by_bbox
from dyn_filter3d.core.preprocess import compute_residual_candidates
from dyn_filter3d.core.tracking import SimpleTracker
from dyn_filter3d.structure.transform import Transform
from dyn_filter3d.structure.voxel import VoxelizationResult, voxelize_points


@dataclass
class FrameData:
    """One buffered frame."""

    frame_idx: int
    ts_sec: float
    T_world_sensor: Transform
    points_sensor: np.ndarray  # (N, 3)


class DynamicFilter:
    """Dynamic point filtering using DBSCAN/HDBSCAN over a sliding window.

    Clustering is performed on supervoxel voxels aggregated over the last N frames.
    Optionally, time is appended as a 4th dimension: (x, y, z, time_scale*(t - t0)).
    """

    def __init__(
        self,
        window_size: int = 12,
        voxel_size: float = 0.06,
        cluster_cfg: ClusterConfig = ClusterConfig(mode="hdbscan"),
        use_time: bool = True,
        time_scale: float = 1.0,
        # Height filter (world Z axis assumed "up"):
        height_min: float = 0.05,
        height_max: float = 2.20,
        # Residual candidates:
        use_residual: bool = True,
        tau0: float = 0.08,
        tau_k: float = 0.01,
        max_nn_dist: float = 2.0,
        residual_ref_window: int = 9,
        residual_ref_voxel: float = 0.06,
        # Dynamic decision:
        min_frames: int = 2,
        v_min: float = 0.4,
        # BBox post-filter:
        use_bbox_filter: bool = True,
        bbox_cluster_eps: float = 0.30,
        bbox_cluster_min_samples: int = 3,
        bbox_drop_noise: bool = True,
        bbox_min_xy: float = 0.10,
        bbox_max_xy: float = 1.20,
        bbox_min_z: float = 0.20,
        bbox_max_z: float = 2.50,
        # Tracking confirmation:
        use_tracking: bool = True,
        confirm_hits: int = 2,
        track_max_dist: float = 0.8,
        expand_mode: str = "cylinder",  # none, sphere, cylinder
        expand_radius: float = 0.0,  # for sphere
        expand_rxy: float = 0.20,  # for cylinder
        expand_z_down: float = 1.40,  # for cylinder
        expand_z_up: float = 0.60,  # for cylinder
        expand_min_hits: int = 1,
    ):
        """Initialize filter parameters.

        Args:
            window_size: Number of recent frames to keep.
            voxel_size: Voxel size for supervoxels (meters).
            cluster_cfg: DBSCAN/HDBSCAN configuration.
            use_time: If True, cluster in 4D (XYZ + scaled time).
            time_scale: Scale converting seconds to "meters":
            t_feature = time_scale*(t - t0).
            min_frames: Cluster must appear in >= this many unique timestamps to
            be dynamic.
            v_min: Minimum speed (m/s) to classify a cluster as dynamic.
        """

        self._window_size = int(window_size)
        self._voxel_size = float(voxel_size)

        self._clusterer = Clusterer(cluster_cfg)
        self._use_time = bool(use_time)
        self._time_scale = float(time_scale)

        self._height_min = float(height_min)
        self._height_max = float(height_max)

        self._use_residual = bool(use_residual)
        self._tau0 = float(tau0)
        self._tau_k = float(tau_k)
        self._max_nn_dist = float(max_nn_dist)
        self._residual_ref_window = int(residual_ref_window)
        self._residual_ref_voxel = float(residual_ref_voxel)

        self._min_frames = int(min_frames)
        self._v_min = float(v_min)

        self._use_bbox_filter = bool(use_bbox_filter)
        self._bbox_cluster_eps = float(bbox_cluster_eps)
        self._bbox_cluster_min_samples = int(bbox_cluster_min_samples)
        self._bbox_drop_noise = bool(bbox_drop_noise)
        self._bbox_min_xy = float(bbox_min_xy)
        self._bbox_max_xy = float(bbox_max_xy)
        self._bbox_min_z = float(bbox_min_z)
        self._bbox_max_z = float(bbox_max_z)

        self._expand_mode = str(expand_mode)
        self._expand_radius = float(expand_radius)
        self._expand_rxy = float(expand_rxy)
        self._expand_z_down = float(expand_z_down)
        self._expand_z_up = float(expand_z_up)
        self._expand_min_hits = int(expand_min_hits)

        self._use_tracking = bool(use_tracking)
        self._tracker = (
            SimpleTracker(
                max_dist=float(track_max_dist), confirm_hits=int(confirm_hits)
            )
            if self._use_tracking
            else None
        )

        self._buffer: deque[FrameData] = deque(maxlen=self._window_size)

    def add_pointcloud(self, frame: FrameData) -> None:
        """Add a point cloud frame to the internal buffer."""
        self._buffer.append(frame)

    def add_and_predict(
        self, frame: FrameData
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Add frame and compute dynamic mask for the current frame.

        Returns:
            dynamic_mask: (N,) boolean mask over frame.points_sensor.
            debug: Useful world-frame arrays for visualization.
        """
        self.add_pointcloud(frame)

        # --- Prepare raw world points for current frame
        points_sensor_raw = np.asarray(frame.points_sensor, dtype=np.float64)
        N_raw = points_sensor_raw.shape[0]
        world_raw = frame.T_world_sensor.transform_points(points_sensor_raw)

        # Height filter in world frame (Z up).
        keep_h = self._height_mask(world_raw)
        world_h = world_raw[keep_h]

        if len(self._buffer) < 2 or world_h.shape[0] == 0:
            labels_raw = np.full((N_raw,), -1, dtype=np.int32)
            dyn_raw = np.zeros((N_raw,), dtype=bool)
            return dyn_raw, self._build_debug_dict(
                frame_idx=frame.frame_idx,
                ts_sec=frame.ts_sec,
                world_points=world_raw,
                dynamic_mask=dyn_raw,
                point_cluster_labels=labels_raw,
                voxels=np.zeros((0, 3), dtype=np.float64),
                centroid_labels=np.zeros((0,), dtype=np.int32),
                features=np.zeros(
                    (0, 3 + (1 if self._use_time else 0)), dtype=np.float64
                ),
            )

        all_voxels: list[np.ndarray] = []
        all_times: list[np.ndarray] = []
        all_weights: list[np.ndarray] = []
        all_frame_ids: list[np.ndarray] = []

        labels_h_points = np.full((world_h.shape[0],), -1, dtype=np.int32)

        current_cand_to_global: np.ndarray | None = None
        current_cand_idx_h: np.ndarray | None = None

        buf_list = list(self._buffer)

        global_offset = 0
        ref_queue: deque[np.ndarray] = deque(maxlen=max(1, self._residual_ref_window))

        for fr in buf_list:
            pts_sensor = np.asarray(fr.points_sensor, dtype=np.float64)
            world_pts_raw = fr.T_world_sensor.transform_points(pts_sensor)

            keep = self._height_mask(world_pts_raw)
            world_pts = world_pts_raw[keep]
            ranges = np.linalg.norm(pts_sensor, axis=1)[keep]

            # Residual candidates (optional), using previous frame in buffer.
            cand_mask = np.ones((world_pts.shape[0],), dtype=bool)
            if self._use_residual and world_pts.shape[0] > 0:
                if len(ref_queue) == 0:
                    # No reference yet -> keep all as candidates for this frame
                    cand_mask = np.ones((world_pts.shape[0],), dtype=bool)
                else:
                    ref_world = np.vstack(list(ref_queue))  # reference cloud (world)

                    # Optional: downsample reference for stable NN + speed
                    if self._residual_ref_voxel > 0.0 and ref_world.shape[0] > 0:
                        ref_vox = voxelize_points(ref_world, self._residual_ref_voxel)
                        ref_world = ref_vox.voxels  # use reference voxels

                    cand_mask = compute_residual_candidates(
                        curr_world=world_pts,
                        prev_world=ref_world,  # NOTE: window reference
                        curr_range=ranges,
                        tau0=self._tau0,
                        tau_k=self._tau_k,
                        max_nn_dist=self._max_nn_dist,
                    )

            world_cand = world_pts[cand_mask]

            # If no candidates, just advance residual prev and continue.
            if world_cand.shape[0] == 0:
                to_add = world_pts
                if self._residual_ref_voxel > 0.0 and to_add.shape[0] > 0:
                    add_vox = voxelize_points(to_add, self._residual_ref_voxel)
                    to_add = add_vox.voxels
                ref_queue.append(to_add)
                continue

            if self._voxel_size <= 0.0:
                vox = VoxelizationResult(
                    voxels=world_cand,
                    weights=np.ones((world_cand.shape[0],), dtype=np.float64),
                    point_to_voxel=np.arange(world_cand.shape[0], dtype=np.int64),
                    voxel_keys=np.zeros((world_cand.shape[0], 3), dtype=np.int32),
                )
            else:
                vox = voxelize_points(world_cand, self._voxel_size)

            M = vox.voxels.shape[0]
            if M == 0:
                to_add = world_pts
                if self._residual_ref_voxel > 0.0 and to_add.shape[0] > 0:
                    add_vox = voxelize_points(to_add, self._residual_ref_voxel)
                    to_add = add_vox.voxels
                ref_queue.append(to_add)
                continue

            all_voxels.append(vox.voxels)
            all_times.append(np.full((M,), fr.ts_sec, dtype=np.float64))
            all_weights.append(vox.weights)
            all_frame_ids.append(np.full((M,), fr.frame_idx, dtype=np.int32))

            # If this is the current frame:
            # remember mapping candidate points -> global voxel indices.
            if fr.frame_idx == frame.frame_idx:
                # candidate points are a subset of height-filtered points:
                # build index list
                cand_idx_h = np.flatnonzero(
                    cand_mask
                )  # indices inside height-filtered array for this frame
                # Map from candidate point idx -> global voxel idx
                cand_to_global = global_offset + vox.point_to_voxel
                current_cand_to_global = cand_to_global
                current_cand_idx_h = cand_idx_h

            global_offset += M

            to_add = world_pts
            if self._residual_ref_voxel > 0.0 and to_add.shape[0] > 0:
                add_vox = voxelize_points(to_add, self._residual_ref_voxel)
                to_add = add_vox.voxels
            ref_queue.append(to_add)

        if (
            not all_voxels
            or current_cand_to_global is None
            or current_cand_idx_h is None
        ):
            # No candidates/voxels in window for current frame -> everything static.
            labels_raw = np.full((N_raw,), -1, dtype=np.int32)
            dyn_raw = np.zeros((N_raw,), dtype=bool)
            return dyn_raw, self._build_debug_dict(
                frame_idx=frame.frame_idx,
                ts_sec=frame.ts_sec,
                world_points=world_raw,
                dynamic_mask=dyn_raw,
                point_cluster_labels=labels_raw,
                voxels=np.zeros((0, 3), dtype=np.float64),
                centroid_labels=np.zeros((0,), dtype=np.int32),
                features=np.zeros(
                    (0, 3 + (1 if self._use_time else 0)), dtype=np.float64
                ),
            )

        voxels = np.vstack(all_voxels)
        times = np.concatenate(all_times, axis=0)
        weights = np.concatenate(all_weights, axis=0)
        centroid_frame_ids = np.concatenate(all_frame_ids, axis=0)

        X = self._build_features(voxels, times)
        labels_centroids = self._clusterer.fit_predict(X)

        # Dynamic clusters by motion over time.
        dynamic_cluster_ids = self._classify_dynamic_clusters(
            voxels=voxels,
            times=times,
            weights=weights,
            labels=labels_centroids,
        )

        # Optional tracking confirmation on current-frame cluster voxels.
        if self._tracker is not None and dynamic_cluster_ids:
            dynamic_cluster_ids = self._confirm_by_tracking(
                frame_idx=frame.frame_idx,
                ts_sec=frame.ts_sec,
                voxels=voxels,
                centroid_labels=labels_centroids,
                centroid_frame_ids=centroid_frame_ids,
                dynamic_cluster_ids=dynamic_cluster_ids,
            )

        # Map voxel labels back to current height-filtered points (labels_h_points)
        # Only candidate points receive labels; non-candidates stay -1.
        point_cluster_cand = labels_centroids[current_cand_to_global]
        labels_h_points[current_cand_idx_h] = point_cluster_cand.astype(
            np.int32, copy=False
        )

        # Build raw labels: points removed by height remain -1.
        labels_raw = np.full((N_raw,), -1, dtype=np.int32)
        labels_raw[keep_h] = labels_h_points

        # Dynamic mask on raw points: only those whose label is in dynamic_cluster_ids.
        dyn_raw = np.isin(
            labels_raw, np.array(sorted(dynamic_cluster_ids), dtype=np.int32)
        )

        # Expand dynamic mask to nearby points in the FULL raw cloud (world frame).
        dyn_raw = self._expand_dynamic_mask(
            world_points=world_raw, dynamic_mask=dyn_raw
        )

        # Optional bbox filter (works on voxels across window).
        if self._use_bbox_filter:
            dyn_raw = filter_clusters_by_bbox(
                world_points=world_raw,
                dynamic_mask=dyn_raw,
                cluster_eps=self._bbox_cluster_eps,
                cluster_min_samples=self._bbox_cluster_min_samples,
                drop_noise=self._bbox_drop_noise,
                min_xy=self._bbox_min_xy,
                max_xy=self._bbox_max_xy,
                min_z=self._bbox_min_z,
                max_z=self._bbox_max_z,
            )

        return dyn_raw, self._build_debug_dict(
            frame_idx=frame.frame_idx,
            ts_sec=frame.ts_sec,
            world_points=world_raw,
            dynamic_mask=dyn_raw,
            point_cluster_labels=labels_raw,
            voxels=voxels,
            centroid_labels=labels_centroids.astype(np.int32, copy=False),
            features=X,
        )

    def _height_mask(self, world_points: np.ndarray) -> np.ndarray:
        """Return keep mask based on world Z height."""
        if world_points.shape[0] == 0:
            return np.zeros((0,), dtype=bool)
        z = world_points[:, 2]
        return (z >= self._height_min) & (z <= self._height_max)

    def _build_features(self, voxels: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Build feature matrix for clustering: XYZ or XYZ + scaled time."""
        if voxels.shape[0] == 0:
            return np.zeros((0, 3 + (1 if self._use_time else 0)), dtype=np.float64)

        if not self._use_time:
            return voxels.astype(np.float64, copy=False)

        t0 = float(np.min(times))
        t_feat = self._time_scale * (times - t0)
        return np.concatenate([voxels, t_feat[:, None]], axis=1).astype(
            np.float64, copy=False
        )

    def _expand_dynamic_mask(
        self, world_points: np.ndarray, dynamic_mask: np.ndarray
    ) -> np.ndarray:
        """Expand dynamic mask to nearby points.

        Modes:
            - none: no expansion
            - sphere: 3D radius (expand_radius)
            - cylinder: XY radius (expand_rxy) + Z window (expand_z_down/up)
        """
        mode = self._expand_mode
        wp = np.asarray(world_points, dtype=np.float64)
        mask = np.asarray(dynamic_mask, dtype=bool)

        if mode == "none":
            return mask
        if wp.shape[0] == 0 or not np.any(mask):
            return mask

        if mode == "sphere":
            return self._expand_sphere(wp, mask)

        if mode == "cylinder":
            return self._expand_cylinder(wp, mask)

        raise ValueError(f"Unknown expand_mode: {mode}")

    def _expand_sphere(
        self, world_points: np.ndarray, dynamic_mask: np.ndarray
    ) -> np.ndarray:
        """Sphere expansion: mark points within expand_radius of any dynamic point."""
        if self._expand_radius <= 0.0:
            return dynamic_mask

        wp = world_points
        mask = dynamic_mask

        tree = cKDTree(wp)
        dyn_idx = np.flatnonzero(mask)
        dyn_pts = wp[dyn_idx]

        neigh_lists = tree.query_ball_point(
            dyn_pts, r=float(self._expand_radius), workers=-1
        )

        hits = np.zeros((wp.shape[0],), dtype=np.int32)
        for neigh in neigh_lists:
            if neigh:
                hits[np.asarray(neigh, dtype=np.int64)] += 1

        return mask | (hits >= self._expand_min_hits)

    def _expand_cylinder(
        self, world_points: np.ndarray, dynamic_mask: np.ndarray
    ) -> np.ndarray:
        """Cylinder expansion in world frame.

        Condition for point x to be added around dynamic point p:
            ||x_xy - p_xy|| <= expand_rxy
            and p_z - expand_z_down <= x_z <= p_z + expand_z_up
        """
        if self._expand_rxy <= 0.0 or (
            self._expand_z_down <= 0.0 and self._expand_z_up <= 0.0
        ):
            return dynamic_mask

        wp = world_points
        mask = dynamic_mask

        xy = wp[:, :2]
        z = wp[:, 2]

        dyn_idx = np.flatnonzero(mask)
        dyn_xy = xy[dyn_idx]
        dyn_z = z[dyn_idx]

        tree2d = cKDTree(xy)
        neigh_lists = tree2d.query_ball_point(
            dyn_xy, r=float(self._expand_rxy), workers=-1
        )

        hits = np.zeros((wp.shape[0],), dtype=np.int32)

        z_down = float(self._expand_z_down)
        z_up = float(self._expand_z_up)

        for k, neigh in enumerate(neigh_lists):
            if not neigh:
                continue
            neigh_idx = np.asarray(neigh, dtype=np.int64)
            z0 = float(dyn_z[k])
            z_min = z0 - z_down
            z_max = z0 + z_up
            ok = (z[neigh_idx] >= z_min) & (z[neigh_idx] <= z_max)
            if np.any(ok):
                hits[neigh_idx[ok]] += 1

        return mask | (hits >= self._expand_min_hits)

    def _classify_dynamic_clusters(
        self,
        voxels: np.ndarray,
        times: np.ndarray,
        weights: np.ndarray,
        labels: np.ndarray,
    ) -> set[int]:
        """Classify clusters as dynamic using motion of weighted voxels over time."""
        dyn: set[int] = set()
        cluster_ids = sorted(set(labels.tolist()) - {-1})
        if not cluster_ids:
            return dyn

        for cid in cluster_ids:
            idx = np.where(labels == cid)[0]
            if idx.size == 0:
                continue

            # Weighted voxel per timestamp.
            by_t: dict[float, tuple[np.ndarray, float]] = {}
            for ii in idx:
                tt = float(times[ii])
                w = float(weights[ii])
                if tt not in by_t:
                    by_t[tt] = (voxels[ii] * w, w)
                else:
                    s, sw = by_t[tt]
                    by_t[tt] = (s + voxels[ii] * w, sw + w)

            if len(by_t) < self._min_frames:
                continue

            ts_sorted = sorted(by_t.keys())
            t_first = ts_sorted[0]
            t_last = ts_sorted[-1]
            dt = float(t_last - t_first)
            if dt <= 1e-6:
                continue

            c_first = by_t[t_first][0] / by_t[t_first][1]
            c_last = by_t[t_last][0] / by_t[t_last][1]

            disp = float(np.linalg.norm(c_last - c_first))
            v = disp / dt
            if v >= self._v_min:
                dyn.add(cid)

        return dyn

    def _confirm_by_tracking(
        self,
        frame_idx: int,
        ts_sec: float,
        voxels: np.ndarray,
        centroid_labels: np.ndarray,
        centroid_frame_ids: np.ndarray,
        dynamic_cluster_ids: set[int],
    ) -> set[int]:
        """Keep only clusters whose track is confirmed."""
        assert self._tracker is not None

        # Compute one voxel per dynamic cluster for the CURRENT frame.
        cluster_centers: list[np.ndarray] = []
        cluster_ids_list: list[int] = []

        for cid in sorted(dynamic_cluster_ids):
            idx = np.where(
                (centroid_labels == cid) & (centroid_frame_ids == frame_idx)
            )[0]
            if idx.size == 0:
                continue
            cluster_centers.append(np.mean(voxels[idx], axis=0))
            cluster_ids_list.append(cid)

        if not cluster_centers:
            return set()

        centers = np.vstack(cluster_centers)
        mapping = self._tracker.update(
            ts=ts_sec, voxels=centers
        )  # centroid_idx -> track_id

        confirmed: set[int] = set()
        for local_i, cid in enumerate(cluster_ids_list):
            track_id = mapping.get(local_i)
            if track_id is None:
                continue
            if self._tracker.is_confirmed(track_id):
                confirmed.add(cid)

        return confirmed

    def _build_debug_dict(
        self,
        frame_idx: int,
        ts_sec: float,
        world_points: np.ndarray,
        dynamic_mask: np.ndarray,
        point_cluster_labels: np.ndarray,
        voxels: np.ndarray,
        centroid_labels: np.ndarray,
        features: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Build a consistent debug dict (keys always present)."""
        world_points = np.asarray(world_points, dtype=np.float64)
        dynamic_mask = np.asarray(dynamic_mask, dtype=bool)
        labels = np.asarray(point_cluster_labels, dtype=np.int32)

        world_dyn = (
            world_points[dynamic_mask]
            if world_points.shape[0] == dynamic_mask.shape[0]
            else np.zeros((0, 3))
        )
        world_stat = (
            world_points[~dynamic_mask]
            if world_points.shape[0] == dynamic_mask.shape[0]
            else np.zeros((0, 3))
        )

        return {
            "world_points": world_points,
            "world_points_dynamic": world_dyn.astype(np.float64, copy=False),
            "world_points_static": world_stat.astype(np.float64, copy=False),
            "point_cluster_labels": labels,
            "voxels": np.asarray(voxels, dtype=np.float64),
            "centroid_labels": np.asarray(centroid_labels, dtype=np.int32),
            "features": np.asarray(features, dtype=np.float64),
        }
