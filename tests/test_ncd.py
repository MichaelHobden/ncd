import random
import string

import numpy as np
import pytest

from ncd import (
    AnchorEmbedder,
    char_rank_encode,
    ncd,
    ncd_matrix,
    rank_symbol,
    word_rank_encode,
)

ENGLISH = (
    "It was the best of times, it was the worst of times, it was the age of wisdom, "
    "it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity. "
) * 4


def random_text(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(n))


@pytest.mark.parametrize("compressor", ["zlib", "lzma", "bz2"])
def test_identical_text_is_closer_than_random(compressor):
    same = ncd(ENGLISH, ENGLISH, compressor)
    different = ncd(ENGLISH, random_text(len(ENGLISH), 1), compressor)
    assert same < 0.3
    assert different > 0.8
    assert same < different


def test_symmetric():
    a, b = ENGLISH, random_text(400, 2)
    assert ncd(a, b) == pytest.approx(ncd(b, a))


def test_empty_inputs_do_not_divide_by_zero():
    assert ncd(b"", b"", lambda b: len(b)) == 0.0


def test_accepts_custom_compressor():
    assert 0 <= ncd("abc", "abd", lambda b: len(set(b))) <= 1.5


def test_unknown_compressor():
    with pytest.raises(ValueError):
        ncd("a", "b", "gzip-9000")


def test_matrix_is_symmetric_with_zero_diagonal():
    m = ncd_matrix([ENGLISH, random_text(300, 3), ENGLISH[:200]])
    assert m.shape == (3, 3)
    assert np.allclose(m, m.T)
    assert np.all(np.diag(m) == 0)


def test_anchor_embedder_matches_pairwise_ncd():
    anchors = [ENGLISH, random_text(300, 4)]
    emb = AnchorEmbedder(anchors)
    x = "it was the best of times"
    assert emb.embed(x) == pytest.approx([ncd(x, a) for a in anchors])
    assert emb.embed_many([x, x]).shape == (2, 2)
    assert emb.embed_many([]).shape == (0, 2)


def test_anchor_embedder_needs_anchors():
    with pytest.raises(ValueError):
        AnchorEmbedder([])


def test_rank_symbol():
    assert rank_symbol(0) == "a"
    assert rank_symbol(61) == "9"
    assert rank_symbol(62) == "aa"
    assert len({rank_symbol(i) for i in range(5000)}) == 5000
    with pytest.raises(ValueError):
        rank_symbol(-1)


def _relabel(text: str, seed: int) -> str:
    """Apply a random one-to-one substitution to every non-space character."""
    alphabet = sorted({c for c in text if not c.isspace()})
    rng = random.Random(seed)
    targets = [chr(0x0600 + i) for i in range(len(alphabet))]  # Arabic block: a different script
    rng.shuffle(targets)
    table = dict(zip(alphabet, targets, strict=True))
    return "".join(table.get(c, c) for c in text)


def test_char_rank_encoding_ignores_the_alphabet():
    assert char_rank_encode(ENGLISH) == char_rank_encode(_relabel(ENGLISH, 5))


def test_word_rank_encoding_ignores_the_alphabet_and_keeps_lines():
    text = "the cat sat\non the mat\nthe end"
    assert word_rank_encode(text) == word_rank_encode(_relabel(text, 6))
    assert word_rank_encode(text).count("\n") == 2


def test_rank_encoding_makes_cross_script_texts_comparable():
    relabelled = _relabel(ENGLISH, 7)
    raw = ncd(ENGLISH, relabelled)
    ranked = ncd(char_rank_encode(ENGLISH), char_rank_encode(relabelled))
    assert ranked < raw
