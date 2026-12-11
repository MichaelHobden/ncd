"""Normalised compression distance, with rank encodings for cross-script comparison."""

from .compressors import COMPRESSORS, bz2_size, lzma_size, zlib_size
from .distance import AnchorEmbedder, ncd, ncd_from_sizes, ncd_matrix
from .encode import char_rank_encode, rank_symbol, word_rank_encode

__all__ = [
    "COMPRESSORS",
    "AnchorEmbedder",
    "bz2_size",
    "char_rank_encode",
    "lzma_size",
    "ncd",
    "ncd_from_sizes",
    "ncd_matrix",
    "rank_symbol",
    "word_rank_encode",
    "zlib_size",
]

__version__ = "0.1.0"
