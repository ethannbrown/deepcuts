import pandas as pd

from config import MIN_TRACKS


def solo_sample(df: pd.DataFrame, min_tracks: int = MIN_TRACKS) -> pd.DataFrame:
    """Solo tracks of artists with at least min_tracks of them."""
    solo = df[~df['is_multi']]
    counts = solo.groupby('uuid', observed=True)['uuid'].transform('size')
    return solo[counts >= min_tracks]
