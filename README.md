# ncd

Normalised compression distance (NCD) for Python, plus **rank encodings** that let you compare texts written in different scripts.

```
NCD(x, y) = (C(xy) − min(C(x), C(y))) / max(C(x), C(y))
```

`C` is the length of the compressed input. If two texts share structure, compressing them together costs little more than compressing the larger one alone, so the distance is near 0. Unrelated texts score near 1. It needs no features, no training and no knowledge of the language. The compressor does the work.

## Why the rank encodings

Raw NCD between texts in different scripts mostly measures the alphabet. Arabic and Latin text share no bytes, so they look maximally distant whatever they say.

`char_rank_encode` and `word_rank_encode` replace each character (or word) with its frequency rank *within that text*. The alphabet disappears and the shape is kept: how often the commonest symbol recurs, how words repeat, how lines are built. Both encodings are unchanged by any one-to-one relabelling of symbols. The tests check this by remapping English into Arabic code points.

That property is exactly what you need to compare an unknown script with known ones. It is why this library exists: I pulled it out of [voynich-ncd](https://github.com/MichaelHobden/voynich-ncd), my analysis of the Voynich manuscript.

## Usage

```python
from ncd import ncd, ncd_matrix, AnchorEmbedder, char_rank_encode

ncd("the cat sat on the mat", "the cat sat on the hat")  # small
ncd("the cat sat on the mat", "qz8!x0v#k2l@p9r$w1y%")  # close to 1

# Pairwise matrix: each item is compressed alone only once
ncd_matrix(texts, compressor="lzma")

# Turn a distance into features: one dimension per anchor text,
# so PCA, clustering or a classifier can work on the vectors
emb = AnchorEmbedder([char_rank_encode(a) for a in anchors], compressor="lzma")
X = emb.embed_many([char_rank_encode(t) for t in texts])
```

### Compressors

| Name | Notes |
|------|-------|
| `zlib` (default) | Raw DEFLATE with no header. Fast, but its 32 KB window misses long-range structure. |
| `lzma` | Raw LZMA2. Slower, with a large dictionary. Better for longer texts. |
| `bz2` | Block-sorting, so it is less sensitive to concatenation order. |

Any function `bytes -> int` also works as a compressor. Headers are stripped where possible, because fixed overhead dominates short inputs.

Real compressors are not perfectly symmetric, so `C(xy)` is taken as the mean of `C(xy)` and `C(yx)`.

## Install

```bash
pip install git+https://github.com/MichaelHobden/ncd
```

## Notes

- Extracted from a private research project and written with [Claude Code](https://claude.com/claude-code). The approach and how it is applied are mine.
- Reference: Cilibrasi & Vitányi, *Clustering by Compression*, IEEE Transactions on Information Theory, 2005.

MIT licence.
