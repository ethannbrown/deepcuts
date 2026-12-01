import pandas as pd

from config import LIVE_THRESHOLD
from src.prepare.text import base, in_label

# Labels match only inside brackets or after a spaced dash (see in_label)
LIVE_WORDS = r'\blive\b|\bao\s+vivo\b|\ben\s+vivo\b|\ben\s+directo\b|\bdal\s+vivo\b|unplugged'
LIVE_LABEL = in_label(LIVE_WORDS)

# Versions kept on purpose as different audio
VERSIONS = in_label(rf'{LIVE_WORDS}|remix|acoustic|\bdemo\b|re-?record|taylor.s\s+version')


def filler_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Version, live, spoken, and short flags, plus whether a track is any of them."""
    flags = pd.DataFrame(index=df.index)
    flags['is_version'] = df['title'].fillna('').str.contains(VERSIONS)
    flags['is_live'] = df['liveness'] > LIVE_THRESHOLD
    flags['is_spoken'] = df['is_spoken'].astype(bool)
    flags['is_short'] = df['is_short'].astype(bool)
    flags['is_filler'] = flags.any(axis=1)
    return flags


def live_dupes(df: pd.DataFrame) -> pd.Series:
    """Whether each track is live and its artist has a non-live track with the same base title."""
    live = (df['liveness'] > LIVE_THRESHOLD) | df['title'].fillna('').str.contains(LIVE_LABEL)
    titles = df['title'].map(base)

    # Decided by rule, never by which version is more popular
    has_studio = (~live).groupby([df['uuid'], titles], observed=True).transform('any')
    return (live & has_studio).rename('is_live_dupe')
