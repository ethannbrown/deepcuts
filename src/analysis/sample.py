import pandas as pd

from config import MIN_TRACKS


def solos(df: pd.DataFrame, min_tracks: int = MIN_TRACKS) -> pd.DataFrame:
    """Solo tracks of artists with at least the minimum solo tracks."""
    solo = df[~df['is_multi']]
    counts = solo.groupby('uuid', observed=True)['uuid'].transform('size')
    return solo[counts >= min_tracks]
