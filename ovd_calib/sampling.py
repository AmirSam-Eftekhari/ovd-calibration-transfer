"""Deterministic, seeded image sampling (used e.g. by inference ``--max-images``)."""

from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np

from .errors import ConfigError


def sample_image_ids(image_ids: Iterable[int], n: Optional[int], seed: int) -> List[int]:
    """Return ``n`` image ids sampled uniformly without replacement, sorted ascending.

    ``n=None`` returns all ids (sorted). Sampling depends only on the sorted set
    of ids and ``seed``, never on input order, so the same (ids, n, seed) always
    yields the same sample. The result is sorted so execution order is
    reproducible too.
    """
    ids = sorted(set(int(i) for i in image_ids))
    if not ids:
        raise ConfigError("cannot sample from an empty image list")
    if n is None:
        return ids
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ConfigError(f"sample size must be a positive integer or None, got {n!r}")
    if n < 1:
        raise ConfigError(f"sample size must be >= 1, got {n}")
    if n > len(ids):
        raise ConfigError(f"sample size {n} exceeds the number of available images ({len(ids)})")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ConfigError(f"seed must be a non-negative integer, got {seed!r}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.asarray(ids, dtype=np.int64), size=int(n), replace=False)
    return sorted(int(i) for i in chosen)
