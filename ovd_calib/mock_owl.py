"""MOCK OWLv2-like processor/model producing raw ``logits`` / ``pred_boxes``.

NOT OWLv2. Used for (a) the synthetic end-to-end experiment and (b) tests of the
inference code path without downloading a model. The mock reproduces the
*structural* property the experiment relies on: the logit of class c for a query
depends only on the query and on the text of class c (never on other classes'
texts), and ``pred_boxes`` are normalised (cx, cy, w, h) relative to the padded
square.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class MockImage:
    def __init__(self, name: str, w: int, h: int, image_id: Optional[int] = None):
        self.name, self.size, self.image_id = name, (w, h), image_id


class MockInputs(dict):
    def __init__(self, texts, image):
        super().__init__(texts=texts, image=image)
        self.device = None

    def to(self, device):
        self.device = device
        return self


class MockProcessor:
    """Only the call interface (independent mode needs no HF post-processing)."""

    def __call__(self, text, images, return_tensors):
        assert return_tensors == "pt" and len(text) == 1
        return MockInputs(text[0], images)


class SyntheticRawOwl:
    """Deterministic raw-output generator driven by ground-truth objects.

    Queries depend only on (seed, image id): the same boxes and latent scores for every
    prompt set. Text enters only through ``text_params[text] = (temperature, bias)``
    applied to that class's own latent score: ``logit = T * z + b`` (planted
    distortion, synthetic only).
    """

    def __init__(self, objects_by_image: Dict[int, List[Tuple[int, List[float], float]]],
                 categories: Sequence[int], text_params: Dict[str, Tuple[float, float]],
                 n_queries: int = 40, recall: float = 0.85, seed: int = 0):
        self.objects = objects_by_image
        self.categories = list(categories)
        self.text_params = text_params
        self.n_queries = n_queries
        self.recall = recall
        self.seed = seed

    def _latents(self, image: MockImage):
        w, h = image.size
        side = float(max(w, h))
        rng = np.random.default_rng([self.seed, int(image.image_id)])
        n_c = len(self.categories)
        boxes = np.zeros((self.n_queries, 4))
        z = rng.normal(-3.5, 1.0, size=(self.n_queries, n_c))   # background latent, per class
        q = 0
        for cat, (x, y, bw, bh), diff in self.objects.get(int(image.image_id), []):
            if rng.random() > self.recall:
                continue
            for k in range(int(rng.integers(1, 3))):             # 1-2 proposals per object (duplicates)
                if q >= self.n_queries:
                    break
                poor = (k > 0) or rng.random() < 0.1
                s = 0.30 if poor else 0.04
                nx, ny = x + rng.normal(0, s * bw), y + rng.normal(0, s * bh)
                nw, nh = max(2.0, bw * np.exp(rng.normal(0, s))), max(2.0, bh * np.exp(rng.normal(0, s)))
                boxes[q] = [(nx + nw / 2) / side, (ny + nh / 2) / side, nw / side, nh / side]
                z[q, self.categories.index(cat)] = 1.5 - 0.8 * diff + rng.normal(0, 0.8) - (1.0 if poor else 0.0)
                q += 1
        for r in range(q, self.n_queries):                         # background proposals
            bw, bh = rng.uniform(20, 150, 2)
            x, y = rng.uniform(0, max(1.0, w - bw)), rng.uniform(0, max(1.0, h - bh))
            boxes[r] = [(x + bw / 2) / side, (y + bh / 2) / side, bw / side, bh / side]
        return boxes, z

    def __call__(self, texts, image):
        boxes, z = self._latents(image)
        logits = np.empty_like(z)
        for j, t in enumerate(texts):
            temp, bias = self.text_params.get(t, (1.0, 0.0))
            logits[:, j] = temp * z[:, j] + bias
        return SimpleNamespace(logits=[logits], pred_boxes=[boxes])
