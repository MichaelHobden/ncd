"""Normalised compression distance.

    NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))

If two strings share structure, compressing them together costs little more
than compressing the larger one alone, so NCD is near 0. Unrelated strings
give values near 1. Real compressors are not perfectly symmetric, so C(xy) is
taken as the mean of C(xy) and C(yx).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .compressors import Compressor, get_compressor


def _as_bytes(x: str | bytes) -> bytes:
    return x.encode("utf-8") if isinstance(x, str) else x


def ncd_from_sizes(cx: int, cy: int, cxy: float) -> float:
    """NCD from precomputed compressed sizes."""
    hi = max(cx, cy)
    if hi == 0:
        return 0.0
    return (cxy - min(cx, cy)) / hi


def ncd(x: str | bytes, y: str | bytes, compressor: str | Compressor = "zlib") -> float:
    """Normalised compression distance between two strings or byte strings."""
    c = get_compressor(compressor)
    xb, yb = _as_bytes(x), _as_bytes(y)
    cxy = (c(xb + yb) + c(yb + xb)) / 2
    return ncd_from_sizes(c(xb), c(yb), cxy)


def ncd_matrix(items: Sequence[str | bytes], compressor: str | Compressor = "zlib") -> np.ndarray:
    """Symmetric pairwise NCD matrix. Each item is compressed alone only once."""
    c = get_compressor(compressor)
    data = [_as_bytes(x) for x in items]
    sizes = [c(b) for b in data]
    n = len(data)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            cxy = (c(data[i] + data[j]) + c(data[j] + data[i])) / 2
            out[i, j] = out[j, i] = ncd_from_sizes(sizes[i], sizes[j], cxy)
    return out


class AnchorEmbedder:
    """Embed texts as vectors of NCD to a fixed set of anchor texts.

    This turns a distance into features: with k anchors every text becomes a
    point in R^k, so ordinary tools (PCA, clustering, classifiers) apply.
    Anchor sizes are computed once and reused for every text embedded.
    """

    def __init__(self, anchors: Sequence[str | bytes], compressor: str | Compressor = "zlib") -> None:
        if not anchors:
            raise ValueError("need at least one anchor")
        self._c = get_compressor(compressor)
        self._anchors = [_as_bytes(a) for a in anchors]
        self._sizes = [self._c(a) for a in self._anchors]

    @property
    def dim(self) -> int:
        return len(self._anchors)

    def embed(self, text: str | bytes) -> np.ndarray:
        xb = _as_bytes(text)
        cx = self._c(xb)
        c = self._c
        return np.array(
            [
                ncd_from_sizes(cx, ca, (c(xb + a) + c(a + xb)) / 2)
                for a, ca in zip(self._anchors, self._sizes, strict=True)
            ]
        )

    def embed_many(self, texts: Sequence[str | bytes]) -> np.ndarray:
        return np.vstack([self.embed(t) for t in texts]) if texts else np.empty((0, self.dim))
