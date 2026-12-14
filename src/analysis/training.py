import numpy as np
import pandas as pd

from config import MAX_PAIRS


def sample_pairs(
    songs: pd.DataFrame, feats: list[str], rng: np.random.Generator, max_pairs: int = MAX_PAIRS
) -> pd.DataFrame:
    """Build a dataframe of randomly sampled song pairs from one artist (at most max_pairs)."""
    pops = songs['popularity'].to_numpy(dtype=float)
    i, j = np.triu_indices(len(songs), k=1)

    keep = pops[i] != pops[j]  # Only keep pairs with differing popularities for scoring
    i, j = i[keep], j[keep]

    n = len(i)
    sample = rng.choice(n, size=min(n, max_pairs), replace=False)
    i, j = i[sample], j[sample]

    X = songs[feats].to_numpy(dtype=float)
    delta = X[i] - X[j]
    y = pops[i] > pops[j]

    mask = rng.random(len(y)) < 0.5
    delta[mask] = -delta[mask]
    y[mask] = ~y[mask]

    df = pd.DataFrame(delta, columns=feats)
    df['target'] = y.astype(int)

    return df


def training_pairs(
    df: pd.DataFrame, feats: list[str], rng: np.random.Generator, max_pairs: int = MAX_PAIRS
) -> pd.DataFrame:
    """Build a dataframe of pairs for modeling."""
    tables = []
    for _, songs in df.groupby('uuid', observed=True):
        tables.append(sample_pairs(songs, feats, rng, max_pairs))

    return pd.concat(tables, ignore_index=True)
