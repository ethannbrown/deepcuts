import pandas as pd

from config import DATASET, LIVE_THRESHOLD
from src.analysis.flags import LIVE_LABEL, filler_flags
from src.analysis.sample import solo_sample


def main() -> None:
    cols = ['uuid', 'title', 'is_multi', 'liveness', 'speechiness', 'is_spoken', 'is_short']
    df = solo_sample(pd.read_parquet(DATASET, columns=cols))
    print(f'Checked {len(df):,} solo tracks')

    # Scale check: Spotify's medians are roughly 0.13 for liveness and 0.05 for speechiness
    print(f'Median liveness is {df["liveness"].median():.3f} and median speechiness {df["speechiness"].median():.3f}')

    # Does the liveness threshold find live tracks? Checked against tracks labeled live
    labeled = df['title'].fillna('').str.contains(LIVE_LABEL)
    above = df['liveness'] > LIVE_THRESHOLD
    print(f'{labeled.mean():.1%} of tracks carry a live label')
    print(f'{labeled[above].mean():.1%} of tracks above {LIVE_THRESHOLD} liveness carry a live label')
    print(f'{above[labeled].mean():.1%} of labeled live tracks and {above[~labeled].mean():.1%} of the rest clear it')

    flags = filler_flags(df)
    for col in flags:
        print(f'{col} marks {flags[col].sum():,} tracks ({flags[col].mean():.1%})')


if __name__ == '__main__':
    main()
