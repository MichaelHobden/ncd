"""Rank encodings: compare structure across languages and scripts.

Raw NCD between texts in different scripts mostly measures the alphabet:
Arabic and Latin text share no bytes, so they look maximally distant whatever
they say. Replacing each symbol by its frequency rank *within the text*
removes the alphabet and keeps the shape: how often the most common symbol
recurs, how words repeat, how lines are built.

Both encodings are invariant under any one-to-one relabelling of symbols,
which is exactly the property needed to compare an unknown script with known
ones.
"""

from __future__ import annotations

from collections import Counter

SYMBOLS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def rank_symbol(rank: int) -> str:
    """Map a rank to a short ASCII token: 0 -> 'a', 61 -> '9', 62 -> 'aa', ..."""
    if rank < 0:
        raise ValueError("rank must be non-negative")
    if rank < len(SYMBOLS):
        return SYMBOLS[rank]
    rank -= len(SYMBOLS)
    hi, lo = divmod(rank, len(SYMBOLS))
    return rank_symbol(hi) + SYMBOLS[lo]


def _order(counts: Counter) -> dict:
    # Ties are broken by first appearance, so equal inputs encode identically.
    return {sym: i for i, (sym, _) in enumerate(counts.most_common())}


def char_rank_encode(text: str) -> str:
    """Replace each non-whitespace character by its frequency rank in ``text``.

    Whitespace is kept, so word and line structure survive.
    """
    order = _order(Counter(ch for ch in text if not ch.isspace()))
    return "".join(ch if ch.isspace() else rank_symbol(order[ch]) for ch in text)


def word_rank_encode(text: str) -> str:
    """Replace each word type by its frequency rank in ``text``, keeping line breaks."""
    order = _order(Counter(text.split()))
    return "\n".join(" ".join(rank_symbol(order[w]) for w in line.split()) for line in text.splitlines())
