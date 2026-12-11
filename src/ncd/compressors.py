"""Compressors used as the approximation of Kolmogorov complexity.

Each compressor is a function ``bytes -> int`` returning a compressed length.
Headers and checksums are stripped (raw streams) so short inputs are not
dominated by fixed overhead.
"""

from __future__ import annotations

import bz2
import lzma
import zlib
from collections.abc import Callable

Compressor = Callable[[bytes], int]


def zlib_size(data: bytes, level: int = 9) -> int:
    """Raw DEFLATE length (no zlib header or checksum). Fast, 32 KB window."""
    co = zlib.compressobj(level=level, wbits=-15)
    return len(co.compress(data) + co.flush())


_LZMA_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 6}]


def lzma_size(data: bytes) -> int:
    """Raw LZMA2 length. Slower, but its large dictionary sees long-range structure."""
    return len(lzma.compress(data, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS))


def bz2_size(data: bytes) -> int:
    """bzip2 length. Block-sorting, so less sensitive to concatenation order."""
    return len(bz2.compress(data, compresslevel=9))


COMPRESSORS: dict[str, Compressor] = {
    "zlib": zlib_size,
    "lzma": lzma_size,
    "bz2": bz2_size,
}


def get_compressor(name_or_fn: str | Compressor) -> Compressor:
    if callable(name_or_fn):
        return name_or_fn
    try:
        return COMPRESSORS[name_or_fn]
    except KeyError:
        raise ValueError(f"unknown compressor {name_or_fn!r}; choose from {sorted(COMPRESSORS)}") from None
