import argparse
from pathlib import Path

from dyn_filter3d.core.clustering import ClusterConfig
from dyn_filter3d.filter import DynamicFilter, FrameData
from dyn_filter3d.structure.transform import Transform
from dyn_filter3d.utils.file import load_dataset, read_pcd_xyz
from dyn_filter3d.utils.viz import (
    init_rerun,
    log_clusters_points,
    log_static_dynamic_points,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset_dir",
        type=str,
        help="Path to keyframe_map directory (contains scans/ and poses.csv).",
    )
    parser.add_argument("--spawn", action="store_true", help="Spawn Rerun viewer.")

    # Window + voxel
    parser.add_argument("--window", type=int, default=12, help="Sliding window size N.")
    parser.add_argument("--voxel", type=float, default=0.0, help="Voxel size (m).")

    # Clustering mode
    parser.add_argument(
        "--cluster",
        type=str,
        choices=["dbscan", "hdbscan"],
        default="hdbscan",
        help="Clustering backend.",
    )

    # Time feature flags
    parser.add_argument(
        "--use-time",
        action="store_true",
        help="If set, append scaled time as 4th dimension (XYZ + time_scale*(t-t0)).",
    )
    parser.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="Seconds-to-meters scale for time feature (lambda).",
    )

    # Height filter (world Z)
    parser.add_argument(
        "--height-min",
        type=float,
        default=-0.70,
        help="Remove points with world_z < height_min.",
    )
    parser.add_argument(
        "--height-max",
        type=float,
        default=3.00,
        help="Remove points with world_z > height_max.",
    )

    # Residual candidates
    parser.add_argument(
        "--use-residual",
        action="store_true",
        help="Use residual-based candidate filtering.",
    )
    parser.add_argument(
        "--tau0", type=float, default=0.08, help="Residual base threshold (m)."
    )
    parser.add_argument(
        "--tau-k",
        type=float,
        default=0.005,
        help="Residual threshold slope per meter of range.",
    )
    parser.add_argument(
        "--max-nn-dist",
        type=float,
        default=2.0,
        help="Clamp NN distance in residual (m).",
    )
    parser.add_argument(
        "--residual-ref-window",
        type=int,
        default=4,
        help="How many previous frames to build residual reference from.",
    )
    parser.add_argument(
        "--residual-ref-voxel",
        type=float,
        default=0.0,
        help="Voxel size (m) for residual reference cloud (0 disables).",
    )

    # DBSCAN params
    parser.add_argument("--dbscan-eps", type=float, default=0.35, help="DBSCAN eps.")
    parser.add_argument(
        "--dbscan-min-samples", type=int, default=15, help="DBSCAN min_samples."
    )

    # HDBSCAN params
    parser.add_argument(
        "--hdbscan-min-cluster-size",
        type=int,
        default=18,
        help="HDBSCAN min_cluster_size.",
    )
    parser.add_argument(
        "--hdbscan-min-samples",
        type=int,
        default=0,
        help="HDBSCAN min_samples (optional; set 0/negative to disable).",
    )

    # Dynamic decision
    parser.add_argument(
        "--min-frames",
        type=int,
        default=2,
        help="Cluster must span >= this many frames.",
    )
    parser.add_argument(
        "--v-min", type=float, default=0.4, help="Min speed (m/s) to call dynamic."
    )

    parser.add_argument(
        "--expand-mode",
        type=str,
        choices=["none", "sphere", "cylinder"],
        default="cylinder",
        help="Expand dynamic mask: none | sphere | cylinder.",
    )
    parser.add_argument(
        "--expand-radius",
        type=float,
        default=0.5,
        help="Sphere expansion radius (m). Used when --expand-mode sphere.",
    )
    parser.add_argument(
        "--expand-rxy",
        type=float,
        default=0.40,
        help="Cylinder XY radius (m). Used when --expand-mode cylinder.",
    )
    parser.add_argument(
        "--expand-z-down",
        type=float,
        default=1.40,
        help="Cylinder expansion downward in Z (m). Used when --expand-mode cylinder.",
    )
    parser.add_argument(
        "--expand-z-up",
        type=float,
        default=0.60,
        help="Cylinder expansion upward in Z (m). Used when --expand-mode cylinder.",
    )
    parser.add_argument(
        "--expand-min-hits",
        type=int,
        default=1,
        help="How many dynamic neighbors must vote for a point to become dynamic.",
    )

    # BBox post-filter
    parser.add_argument(
        "--use-bbox", action="store_true", help="Enable bbox size filter."
    )
    parser.add_argument(
        "--bbox-min-xy", type=float, default=0.40, help="Min bbox size in XY (m)."
    )
    parser.add_argument(
        "--bbox-max-xy", type=float, default=1.20, help="Max bbox size in XY (m)."
    )
    parser.add_argument(
        "--bbox-min-z", type=float, default=0.70, help="Min bbox height (m)."
    )
    parser.add_argument(
        "--bbox-max-z", type=float, default=2.00, help="Max bbox height (m)."
    )

    # Tracking confirmation
    parser.add_argument(
        "--use-tracking",
        action="store_true",
        help="Enable tracking-based confirmation.",
    )
    parser.add_argument(
        "--confirm-hits", type=int, default=2, help="Hits to confirm a track."
    )
    parser.add_argument(
        "--track-max-dist",
        type=float,
        default=0.5,
        help="Track association distance (m).",
    )

    # Visualization modes
    parser.add_argument(
        "--viz-clusters",
        action="store_true",
        help="Visualize all clusters for current frame.",
    )

    args = parser.parse_args()

    root = Path(args.dataset_dir).expanduser().resolve()
    scan_paths, poses = load_dataset(root)

    # only for tests
    # scan_paths, poses = scan_paths[1200:], poses[1200:]

    init_rerun(app_id="dynamic_filter_dbscan_hdbscan", spawn=bool(args.spawn))

    ts0 = float(poses.iloc[0]["ts"])

    hdb_min_samples = args.hdbscan_min_samples
    if hdb_min_samples is not None and hdb_min_samples <= 0:
        hdb_min_samples = None

    cluster_cfg = ClusterConfig(
        mode=args.cluster,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        hdbscan_min_cluster_size=args.hdbscan_min_cluster_size,
        hdbscan_min_samples=hdb_min_samples,
    )

    filt = DynamicFilter(
        window_size=args.window,
        voxel_size=args.voxel,
        cluster_cfg=cluster_cfg,
        use_time=bool(args.use_time),
        time_scale=float(args.time_scale),
        height_min=float(args.height_min),
        height_max=float(args.height_max),
        use_residual=bool(args.use_residual),
        tau0=float(args.tau0),
        tau_k=float(args.tau_k),
        max_nn_dist=float(args.max_nn_dist),
        residual_ref_window=int(args.residual_ref_window),
        residual_ref_voxel=float(args.residual_ref_voxel),
        min_frames=int(args.min_frames),
        v_min=float(args.v_min),
        use_bbox_filter=bool(args.use_bbox),
        bbox_min_xy=float(args.bbox_min_xy),
        bbox_max_xy=float(args.bbox_max_xy),
        bbox_min_z=float(args.bbox_min_z),
        bbox_max_z=float(args.bbox_max_z),
        use_tracking=bool(args.use_tracking),
        confirm_hits=int(args.confirm_hits),
        track_max_dist=float(args.track_max_dist),
        expand_mode=str(args.expand_mode),
        expand_radius=float(args.expand_radius),
        expand_rxy=float(args.expand_rxy),
        expand_z_down=float(args.expand_z_down),
        expand_z_up=float(args.expand_z_up),
        expand_min_hits=int(args.expand_min_hits),
    )

    for i, pcd_path in enumerate(scan_paths):
        row = poses.iloc[i]
        ts = float(row["ts"]) - ts0
        T = Transform.from_xyz_quat(
            xyz=(row["px"], row["py"], row["pz"]),
            quat_xyzw=(row["qx"], row["qy"], row["qz"], row["qw"]),
        )

        pts_sensor = read_pcd_xyz(pcd_path)

        frame = FrameData(
            frame_idx=i,
            ts_sec=ts,
            T_world_sensor=T,
            points_sensor=pts_sensor,
        )

        _, debug = filt.add_and_predict(frame)

        if args.viz_clusters:
            log_clusters_points(
                frame_idx=i,
                ts_sec=ts,
                world_points=debug["world_points"],
                labels=debug["point_cluster_labels"],
                log_path="lidar/clusters",
            )
        else:
            log_static_dynamic_points(
                frame_idx=i,
                ts_sec=ts,
                world_static=debug["world_points_static"],
                world_dynamic=debug["world_points_dynamic"],
                log_prefix="lidar",
            )


if __name__ == "__main__":
    main()
