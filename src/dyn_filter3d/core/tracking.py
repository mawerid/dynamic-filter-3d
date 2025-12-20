from dataclasses import dataclass

import numpy as np


@dataclass
class Track:
    track_id: int
    last_centroid: np.ndarray  # (3,)
    last_ts: float
    hits: int


class SimpleTracker:
    """Nearest-voxel association with confirmation by hits."""

    def __init__(self, max_dist: float = 0.8, confirm_hits: int = 2):
        self._max_dist = float(max_dist)
        self._confirm_hits = int(confirm_hits)
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def update(self, ts: float, voxels: np.ndarray) -> dict[int, int]:
        """Associate voxels to tracks. Returns mapping centroid_idx -> track_id."""
        mapping: dict[int, int] = {}
        if voxels.shape[0] == 0:
            return mapping

        used_tracks: set[int] = set()
        for i in range(voxels.shape[0]):
            c = voxels[i]
            best_id = None
            best_d = 1e9
            for tid, tr in self._tracks.items():
                if tid in used_tracks:
                    continue
                d = float(np.linalg.norm(c - tr.last_centroid))
                if d < best_d:
                    best_d = d
                    best_id = tid

            if best_id is not None and best_d <= self._max_dist:
                tr = self._tracks[best_id]
                tr.last_centroid = c
                tr.last_ts = ts
                tr.hits += 1
                mapping[i] = best_id
                used_tracks.add(best_id)
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = Track(
                    track_id=tid, last_centroid=c, last_ts=ts, hits=1
                )
                mapping[i] = tid
                used_tracks.add(tid)

        return mapping

    def is_confirmed(self, track_id: int) -> bool:
        tr = self._tracks.get(track_id)
        return tr is not None and tr.hits >= self._confirm_hits
