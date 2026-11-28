import numpy as np
import pandas as pd


def grouped_shuffle(
    df: pd.DataFrame, group: str | list[str], rng: np.random.Generator, col: str = 'popularity'
) -> pd.DataFrame:
    """Shuffle a column's values within each group, using the caller's random generator."""
    shuffled = df.copy()
    shuffled[col] = df.groupby(group, observed=True)[col].transform(lambda x: rng.permutation(x.to_numpy()))
    return shuffled


def summarize_null(shuffles: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Summarize each feature's shuffled scores, test pooled accuracy against 50%, and compare with the observed."""
    b = shuffles['shuffle'].nunique()
    summary = (
        shuffles.groupby('feature')
        .agg(
            null_mean=('average', 'mean'),
            null_sd=('average', 'std'),
            null_min=('average', 'min'),
            null_max=('average', 'max'),
            null_pooled=('pooled', 'mean'),
            null_pooled_sd=('pooled', 'std'),
        )
        .reset_index()
    )

    # We use pooled accuracy cause within-artist ties drag the average away from 50% 
    summary['z'] = (summary['null_pooled'] - 0.5) / (summary['null_pooled_sd'] / np.sqrt(b))
    summary['passed'] = summary['z'].abs() <= 3
    summary = summary.merge(
        observed[['feature', 'average']].rename(columns={'average': 'obs_average'}), on='feature', validate='one_to_one'
    )
    summary['effect'] = summary['obs_average'] - summary['null_mean']
    return summary
