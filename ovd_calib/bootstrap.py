"""Image-cluster bootstrap utilities.

Detections from the same image are correlated (shared scene, shared GT,
duplicates of one object), so they are not independent samples. We resample
*images* with replacement and take all detections of each drawn image (with
multiplicity). Confidence intervals are percentile intervals over replicates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .errors import ValidationError


@dataclass(frozen=True)
class ClusterIndex:
    """Positions of each cluster's (image's) rows in an array sorted by cluster.

    ``order`` maps sorted positions back to original row indices. Clusters with
    no rows (images without detections) are kept with zero length, so they
    still occupy a slot when resampling images.
    """

    clusters: np.ndarray  # cluster ids, in resampling order
    start: np.ndarray
    count: np.ndarray
    order: np.ndarray

    @classmethod
    def build(cls, row_cluster: np.ndarray, clusters: np.ndarray) -> "ClusterIndex":
        row_cluster = np.asarray(row_cluster)
        clusters = np.asarray(clusters)
        if np.unique(clusters).size != clusters.size:
            raise ValidationError("cluster ids must be unique")
        unknown = np.setdiff1d(np.unique(row_cluster), clusters)
        if unknown.size:
            raise ValidationError(f"rows reference clusters not in the cluster list: {unknown[:5].tolist()}")
        order = np.argsort(row_cluster, kind="stable")
        sorted_c = row_cluster[order]
        start = np.searchsorted(sorted_c, clusters, side="left")
        end = np.searchsorted(sorted_c, clusters, side="right")
        # searchsorted needs sorted cluster ids for lookup; that holds because
        # we search in sorted_c, and clusters can be in any order.
        return cls(clusters=clusters, start=start, count=end - start, order=order)

    def gather(self, cluster_positions: np.ndarray) -> np.ndarray:
        """Original row indices for the given cluster positions (with repeats)."""
        cluster_positions = np.asarray(cluster_positions, dtype=np.int64)
        counts = self.count[cluster_positions]
        total = int(counts.sum())
        if total == 0:
            return np.zeros(0, dtype=np.int64)
        starts = np.repeat(self.start[cluster_positions], counts)
        offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        return self.order[starts + offsets]

    @property
    def n_clusters(self) -> int:
        return int(self.clusters.size)


def resample_positions(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(0, n, size=n)


def percentile_ci(replicates: np.ndarray, point: float, confidence_level: float) -> Dict[str, float]:
    """Percentile CI over finite replicates; NaN when fewer than 2 are valid."""
    r = np.asarray(replicates, dtype=np.float64)
    r = r[np.isfinite(r)]
    alpha = 1.0 - confidence_level
    if r.size < 2:
        lo = hi = se = float("nan")
    else:
        lo, hi = np.quantile(r, [alpha / 2, 1 - alpha / 2])
        se = float(np.std(r, ddof=1))
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi), "se": se, "n_valid": int(r.size)}
