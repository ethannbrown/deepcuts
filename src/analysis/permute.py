import numpy as np
import pandas as pd


def grouped_shuffle(
    df: pd.DataFrame, group: str | list[str], col: str = 'popularity', *, rng: np.random.Generator
) -> pd.DataFrame:
    """Shuffle a column's values within each group, using the caller's random generator."""
    shuffled = df.copy()
    shuffled[col] = df.groupby(group, observed=True)[col].transform(lambda x: rng.permutation(x.to_numpy()))
    return shuffled


def summarize_null(shuffles: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Summarize each feature's shuffled averages and compare with the observed."""
    b = shuffles['shuffle'].nunique()
    summary = (
        shuffles.groupby('feature')['average']
        .agg(null_mean='mean', null_sd='std', null_min='min', null_max='max')
        .reset_index()
    )
    summary['z'] = (summary['null_mean'] - 0.5) / (summary['null_sd'] / np.sqrt(b))
    summary['passed'] = summary['z'].abs() <= 3
    summary = summary.merge(
        observed[['feature', 'average']].rename(columns={'average': 'obs_average'}), on='feature', validate='one_to_one'
    )
    summary['effect'] = summary['obs_average'] - summary['null_mean']
    return summary
