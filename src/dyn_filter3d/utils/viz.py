import colorsys

import numpy as np
import rerun as rr


def init_rerun(app_id: str, spawn: bool) -> None:
    """Initialize Rerun logging."""
    rr.init(app_id, spawn=spawn)


def log_static_dynamic_points(
    frame_idx: int,
    ts_sec: float,
    world_static: np.ndarray,
    world_dynamic: np.ndarray,
    log_prefix: str = "lidar",
    static_rgb: tuple[int, int, int] = (200, 200, 200),
    dynamic_rgb: tuple[int, int, int] = (255, 60, 60),
    static_radius: float = 0.05,
    dynamic_radius: float = 0.05,
) -> None:
    """Log static/dynamic points to Rerun with distinct colors."""
    rr.set_time("frame", sequence=frame_idx)
    rr.set_time("t", timestamp=ts_sec)

    if world_static.size > 0:
        rr.log(
            f"{log_prefix}/static",
            rr.Points3D(
                world_static,
                colors=np.tile(
                    np.array(static_rgb, dtype=np.uint8), (world_static.shape[0], 1)
                ),
                radii=static_radius,
            ),
        )

    if world_dynamic.size > 0:
        rr.log(
            f"{log_prefix}/dynamic",
            rr.Points3D(
                world_dynamic,
                colors=np.tile(
                    np.array(dynamic_rgb, dtype=np.uint8), (world_dynamic.shape[0], 1)
                ),
                radii=dynamic_radius,
            ),
        )


def _label_to_rgb(label: int) -> tuple[int, int, int]:
    """Deterministic label -> RGB color."""
    if label < 0:
        return (40, 40, 40)  # noise
    # Golden ratio hue hashing for stable nice colors:
    hue = (label * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return (int(255 * r), int(255 * g), int(255 * b))


def log_clusters_points(
    frame_idx: int,
    ts_sec: float,
    world_points: np.ndarray,
    labels: np.ndarray,
    log_path: str = "lidar/clusters",
    radius: float = 0.05,
) -> None:
    """Log all points colored by cluster label."""
    rr.set_time("frame", sequence=frame_idx)
    rr.set_time("t", timestamp=ts_sec)

    if world_points.size == 0:
        return

    labels_i = np.asarray(labels, dtype=np.int32).reshape(-1)
    if labels_i.shape[0] != world_points.shape[0]:
        raise ValueError("labels size must match number of points")

    colors = np.zeros((labels_i.shape[0], 3), dtype=np.uint8)
    # vectorized-ish mapping through unique labels
    for lab in np.unique(labels_i):
        rgb = _label_to_rgb(int(lab))
        colors[labels_i == lab] = np.array(rgb, dtype=np.uint8)

    rr.log(
        log_path,
        rr.Points3D(
            world_points,
            colors=colors,
            radii=radius,
        ),
    )
