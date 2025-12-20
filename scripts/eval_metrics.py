import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from dyn_filter3d.core.clustering import ClusterConfig
from dyn_filter3d.filter import DynamicFilter, FrameData
from dyn_filter3d.metrics import (
    MapAccumulator,
    flicker_rate,
    nn_residual_stats,
)
from dyn_filter3d.structure.transform import Transform
from dyn_filter3d.utils.file import load_dataset, read_pcd_xyz


def make_filter_from_args(args: argparse.Namespace):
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

    return DynamicFilter(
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # ---- filter args (mirror your run_filter.py flags) ----
    p.add_argument(
        "dataset_dir",
        type=str,
        help="Path to keyframe_map directory (contains scans/ and poses.csv).",
    )
    p.add_argument("--spawn", action="store_true", help="Spawn Rerun viewer.")

    # Window + voxel
    p.add_argument("--window", type=int, default=12, help="Sliding window size N.")
    p.add_argument("--voxel", type=float, default=0.0, help="Voxel size (m).")

    # Clustering mode
    p.add_argument(
        "--cluster",
        type=str,
        choices=["dbscan", "hdbscan"],
        default="hdbscan",
        help="Clustering backend.",
    )

    # Time feature flags
    p.add_argument(
        "--use-time",
        action="store_true",
        help="If set, append scaled time as 4th dimension (XYZ + time_scale*(t-t0)).",
    )
    p.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="Seconds-to-meters scale for time feature (lambda).",
    )

    # Height filter (world Z)
    p.add_argument(
        "--height-min",
        type=float,
        default=-0.70,
        help="Remove points with world_z < height_min.",
    )
    p.add_argument(
        "--height-max",
        type=float,
        default=3.00,
        help="Remove points with world_z > height_max.",
    )

    # Residual candidates
    p.add_argument(
        "--use-residual",
        action="store_true",
        help="Use residual-based candidate filtering.",
    )
    p.add_argument(
        "--tau0", type=float, default=0.08, help="Residual base threshold (m)."
    )
    p.add_argument(
        "--tau-k",
        type=float,
        default=0.005,
        help="Residual threshold slope per meter of range.",
    )
    p.add_argument(
        "--max-nn-dist",
        type=float,
        default=2.0,
        help="Clamp NN distance in residual (m).",
    )
    p.add_argument(
        "--residual-ref-window",
        type=int,
        default=4,
        help="How many previous frames to build residual reference from.",
    )
    p.add_argument(
        "--residual-ref-voxel",
        type=float,
        default=0.0,
        help="Voxel size (m) for residual reference cloud (0 disables).",
    )

    # DBSCAN params
    p.add_argument("--dbscan-eps", type=float, default=0.35, help="DBSCAN eps.")
    p.add_argument(
        "--dbscan-min-samples", type=int, default=15, help="DBSCAN min_samples."
    )

    # HDBSCAN params
    p.add_argument(
        "--hdbscan-min-cluster-size",
        type=int,
        default=18,
        help="HDBSCAN min_cluster_size.",
    )
    p.add_argument(
        "--hdbscan-min-samples",
        type=int,
        default=0,
        help="HDBSCAN min_samples (optional; set 0/negative to disable).",
    )

    # Dynamic decision
    p.add_argument(
        "--min-frames",
        type=int,
        default=2,
        help="Cluster must span >= this many frames.",
    )
    p.add_argument(
        "--v-min", type=float, default=0.4, help="Min speed (m/s) to call dynamic."
    )

    p.add_argument(
        "--expand-mode",
        type=str,
        choices=["none", "sphere", "cylinder"],
        default="cylinder",
        help="Expand dynamic mask: none | sphere | cylinder.",
    )
    p.add_argument(
        "--expand-radius",
        type=float,
        default=0.5,
        help="Sphere expansion radius (m). Used when --expand-mode sphere.",
    )
    p.add_argument(
        "--expand-rxy",
        type=float,
        default=0.40,
        help="Cylinder XY radius (m). Used when --expand-mode cylinder.",
    )
    p.add_argument(
        "--expand-z-down",
        type=float,
        default=1.40,
        help="Cylinder expansion downward in Z (m). Used when --expand-mode cylinder.",
    )
    p.add_argument(
        "--expand-z-up",
        type=float,
        default=0.60,
        help="Cylinder expansion upward in Z (m). Used when --expand-mode cylinder.",
    )
    p.add_argument(
        "--expand-min-hits",
        type=int,
        default=1,
        help="How many dynamic neighbors must vote for a point to become dynamic.",
    )

    # BBox post-filter
    p.add_argument("--use-bbox", action="store_true", help="Enable bbox size filter.")
    p.add_argument(
        "--bbox-min-xy", type=float, default=0.40, help="Min bbox size in XY (m)."
    )
    p.add_argument(
        "--bbox-max-xy", type=float, default=1.20, help="Max bbox size in XY (m)."
    )
    p.add_argument(
        "--bbox-min-z", type=float, default=0.70, help="Min bbox height (m)."
    )
    p.add_argument(
        "--bbox-max-z", type=float, default=2.00, help="Max bbox height (m)."
    )

    # Tracking confirmation
    p.add_argument(
        "--use-tracking",
        action="store_true",
        help="Enable tracking-based confirmation.",
    )
    p.add_argument(
        "--confirm-hits", type=int, default=2, help="Hits to confirm a track."
    )
    p.add_argument(
        "--track-max-dist",
        type=float,
        default=0.5,
        help="Track association distance (m).",
    )

    # Visualization modes
    p.add_argument(
        "--viz-clusters",
        action="store_true",
        help="Visualize all clusters for current frame.",
    )
    # ---- metrics args ----
    p.add_argument("--out", type=Path, default=Path("out_metrics"))
    p.add_argument("--save-masks", action="store_true")
    p.add_argument("--m1-over-thr", type=float, default=0.20)
    p.add_argument("--m1-max-dist", type=float, default=2.0)
    p.add_argument("--flicker-max-dist", type=float, default=1.0)
    p.add_argument("--map-voxel", type=float, default=0.10)
    p.add_argument(
        "--map-stride", type=int, default=10, help="Compute M2 every N frames."
    )
    p.add_argument(
        "--map-window-sec",
        type=float,
        default=10.0,
        help="Sliding window length for M2 metrics.",
    )
    p.add_argument(
        "--map-window-max-points",
        type=int,
        default=2_000_000,
        help="Safety cap for points kept in M2 window.",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir: Path = Path(args.dataset_dir).expanduser().resolve()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "masks"
    if args.save_masks:
        masks_dir.mkdir(parents=True, exist_ok=True)

    scan_paths, poses = load_dataset(dataset_dir)

    # only for tests
    scan_paths, poses = scan_paths[1200:2000], poses[1200:2000]

    # Align indices: assumes poses rows correspond to scan indices.
    # If your ts order differs, adapt here.
    # Make relative time:
    ts0 = float(poses["ts"].iloc[0])
    poses = poses.copy()
    poses["t_rel"] = poses["ts"].astype(float) - ts0

    filt = make_filter_from_args(args)

    frames_rows = []
    map_rows = []
    map_acc = MapAccumulator(
        window_sec=float(args.map_window_sec),
        max_points=int(args.map_window_max_points),
    )

    prev_world: np.ndarray | None = None
    prev_mask: np.ndarray | None = None

    for i, pcd_path in enumerate(scan_paths):
        row = poses.iloc[i]
        pts_s = read_pcd_xyz(pcd_path)

        t_rel = float(row["t_rel"])
        txyz = np.array([row["px"], row["py"], row["pz"]], dtype=np.float64)
        qxyzw = np.array([row["qx"], row["qy"], row["qz"], row["qw"]], dtype=np.float64)

        Tws = Transform.from_xyz_quat(quat_xyzw=qxyzw, xyz=txyz)
        world_raw = Tws.transform_points(pts_s)

        frame = FrameData(
            frame_idx=i,
            ts_sec=t_rel,
            T_world_sensor=Tws,
            points_sensor=pts_s,
        )

        # Predict dynamic mask on raw points (bool array size N_raw)
        dyn_raw, debug = filt.add_and_predict(frame)

        dyn_raw = np.asarray(dyn_raw, dtype=bool)
        static_raw = ~dyn_raw

        # --- M1 residual stats BEFORE/AFTER (using prev frame as reference) ---
        # Before: all points (or height-filtered if you want to match method)
        # After: only static points
        m1_before = None
        m1_after = None
        if prev_world is not None:
            m1_before = nn_residual_stats(
                src_xyz=world_raw,
                ref_xyz=prev_world,
                over_threshold=float(args.m1_over_thr),
                max_dist=float(args.m1_max_dist),
            )
            m1_after = nn_residual_stats(
                src_xyz=world_raw[static_raw],
                ref_xyz=prev_world,
                over_threshold=float(args.m1_over_thr),
                max_dist=float(args.m1_max_dist),
            )

        # --- M3 flicker ---
        flicker = float("nan")
        if prev_world is not None and prev_mask is not None:
            flicker = flicker_rate(
                prev_xyz=prev_world,
                prev_mask=prev_mask,
                curr_xyz=world_raw,
                curr_mask=dyn_raw,
                max_dist=float(args.flicker_max_dist),
            )

        # --- accumulate static points for map metrics ---
        map_acc.add(t_rel, world_raw[static_raw])

        if args.save_masks:
            np.save(masks_dir / f"{i:06d}.npy", dyn_raw)

        frames_rows.append(
            {
                "frame": i,
                "t_rel": t_rel,
                "n_points": int(world_raw.shape[0]),
                "dyn_frac": (
                    float(np.mean(dyn_raw)) if world_raw.shape[0] else float("nan")
                ),
                # M1 before
                "m1_before_n": None if m1_before is None else m1_before.n,
                "m1_before_mean": None if m1_before is None else m1_before.mean,
                "m1_before_median": None if m1_before is None else m1_before.median,
                "m1_before_p90": None if m1_before is None else m1_before.p90,
                "m1_before_p95": None if m1_before is None else m1_before.p95,
                "m1_before_frac_over": (
                    None if m1_before is None else m1_before.frac_over
                ),
                # M1 after
                "m1_after_n": None if m1_after is None else m1_after.n,
                "m1_after_mean": None if m1_after is None else m1_after.mean,
                "m1_after_median": None if m1_after is None else m1_after.median,
                "m1_after_p90": None if m1_after is None else m1_after.p90,
                "m1_after_p95": None if m1_after is None else m1_after.p95,
                "m1_after_frac_over": None if m1_after is None else m1_after.frac_over,
                # M3
                "m3_flicker": flicker,
            }
        )

        # M2 periodically
        if i % int(args.map_stride) == 0:
            mm = map_acc.compute_metrics(voxel_size=float(args.map_voxel))
            map_rows.append(
                {
                    "frame": i,
                    "t_rel": t_rel,
                    **asdict(mm),
                }
            )

        prev_world = world_raw
        prev_mask = dyn_raw

    df_frames = pd.DataFrame(frames_rows)
    df_map = pd.DataFrame(map_rows)

    frames_csv = out_dir / "metrics_frames.csv"
    map_csv = out_dir / "metrics_map.csv"
    df_frames.to_csv(frames_csv, index=False)
    df_map.to_csv(map_csv, index=False)

    # Summary aggregates for ablations
    summary = {
        "n_frames": int(df_frames["frame"].nunique()),
        "m1_before_median_med": float(
            df_frames["m1_before_median"].median(skipna=True)
        ),
        "m1_after_median_med": float(df_frames["m1_after_median"].median(skipna=True)),
        "m1_before_p90_med": float(df_frames["m1_before_p90"].median(skipna=True)),
        "m1_after_p90_med": float(df_frames["m1_after_p90"].median(skipna=True)),
        "m3_flicker_mean": float(df_frames["m3_flicker"].mean(skipna=True)),
    }
    if not df_map.empty:
        # last map snapshot
        last = df_map.iloc[-1].to_dict()
        summary.update(
            {
                "m2_entropy_last": float(last.get("entropy", float("nan"))),
                "m2_disp_mean_last": float(last.get("dispersion_mean", float("nan"))),
                "m2_disp_p90_last": float(last.get("dispersion_p90", float("nan"))),
            }
        )

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[OK] wrote: {frames_csv}")
    print(f"[OK] wrote: {map_csv}")
    print(f"[OK] wrote: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
