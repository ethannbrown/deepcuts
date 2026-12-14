import pandas as pd

from config import MIN_TRACKS
from src.analysis.flags import live_dupes


def solos(df: pd.DataFrame, min_tracks: int = MIN_TRACKS) -> pd.DataFrame:
    """Solo tracks of artists with at least the minimum solo tracks."""
    solo = df[~df['is_multi']]
    counts = solo.groupby('uuid', observed=True)['uuid'].transform('size')
    return solo[counts >= min_tracks]


def songs(df: pd.DataFrame, min_tracks: int = MIN_TRACKS) -> pd.DataFrame:
    """Solo tracks that count as songs: no spoken, short, or live-duplicate tracks, with the floor reapplied."""
    solo = df[~df['is_multi']]
    not_songs = solo['is_spoken'].astype(bool) | solo['is_short'].astype(bool) | live_dupes(solo)
    return solos(solo[~not_songs], min_tracks)
