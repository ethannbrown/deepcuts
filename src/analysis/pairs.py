import numpy as np


def score_pairs(feats: np.ndarray, pops: np.ndarray) -> tuple[int, int, int]:
    """Score every unique pair of one artist's songs using one feature.

    A pair is correct if their feature and popularity are concordant.

    Pairs with equal popularity are skipped; pairs with equal feature values are ties.
    """
    if len(feats) != len(pops):
        raise ValueError(f'feats and pops differ in length:\n{len(feats)} feats and {len(pops)} pops')

    feats = np.asarray(feats, dtype=float)
    pops = np.asarray(pops, dtype=float)

    i, j = np.triu_indices(len(feats), k=1)
    feats_sign = np.sign(feats[:, None] - feats[None, :])[i, j]
    pops_sign = np.sign(pops[:, None] - pops[None, :])[i, j]

    distinct_pops = pops_sign != 0
    feat_ties = distinct_pops & (feats_sign == 0)
    scored = distinct_pops & (feats_sign != 0)
    correct = scored & (feats_sign == pops_sign)

    return int(correct.sum()), int(scored.sum()), int(feat_ties.sum())
