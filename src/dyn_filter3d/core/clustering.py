from dataclasses import dataclass
from enum import Enum

import hdbscan
import numpy as np
from sklearn.cluster import DBSCAN


class ClusterMode(str, Enum):
    DBSCAN = "dbscan"
    HDBSCAN = "hdbscan"


@dataclass(frozen=True)
class ClusterConfig:
    """Clustering configuration.

    Attributes:
        mode: 'dbscan' or 'hdbscan'.
        # DBSCAN params:
        dbscan_eps: Neighborhood radius.
        dbscan_min_samples: Min samples for core point.
        # HDBSCAN params:
        hdbscan_min_cluster_size: Minimum cluster size.
        hdbscan_min_samples: Min samples for conservative clustering (optional).
    """

    mode: ClusterMode = ClusterMode.DBSCAN

    dbscan_eps: float = 0.35
    dbscan_min_samples: int = 15

    hdbscan_min_cluster_size: int = 30
    hdbscan_min_samples: int | None = None


class Clusterer:
    """Small wrapper around DBSCAN/HDBSCAN with unified fit_predict API."""

    def __init__(self, cfg: ClusterConfig):
        self._cfg = cfg

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Cluster points X and return labels.

        Args:
            X: (N, D) features.

        Returns:
            labels: (N,) int labels, -1 for noise.
        """
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.int32)

        if self._cfg.mode == "dbscan":
            return self._fit_predict_dbscan(X)

        if self._cfg.mode == "hdbscan":
            return self._fit_predict_hdbscan(X)

        raise ValueError(f"Unknown clustering mode: {self._cfg.mode}")

    def _fit_predict_dbscan(self, X: np.ndarray) -> np.ndarray:
        model = DBSCAN(
            eps=float(self._cfg.dbscan_eps),
            min_samples=int(self._cfg.dbscan_min_samples),
            n_jobs=-1,
        )
        labels = model.fit_predict(X)
        return labels.astype(np.int32, copy=False)

    def _fit_predict_hdbscan(self, X: np.ndarray) -> np.ndarray:
        model = hdbscan.HDBSCAN(
            min_cluster_size=int(self._cfg.hdbscan_min_cluster_size),
            min_samples=(
                None
                if self._cfg.hdbscan_min_samples is None
                else int(self._cfg.hdbscan_min_samples)
            ),
            cluster_selection_method="leaf",
            cluster_selection_epsilon=0.0,
            alpha=1.0,
            metric="euclidean",
            core_dist_n_jobs=-1,
        )
        labels = model.fit_predict(X)
        return labels.astype(np.int32, copy=False)
