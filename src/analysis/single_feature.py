import pandas as pd

from config import AUDIO, DATASET, RESULTS
from src.analysis.flags import filler_flags, live_dupes
from src.analysis.sample import solos
from src.analysis.scoring import score_groups, summarize

COLS = ['uuid', 'title', 'year', 'popularity', *AUDIO, 'genre', 'is_multi', 'is_short', 'is_spoken']


def main() -> None:
    # Load and validate dataset
    df = pd.read_parquet(DATASET, columns=COLS)
    solo = solos(df)

    if solo[COLS].isna().any().any():
        raise ValueError('Invalid dataset: essential columns contain null values.')

    if (solo.groupby('uuid', observed=True)['genre'].nunique() != 1).any():
        raise ValueError('Invalid dataset: must return one genre per artist.')

    # songs: no spoken, short (skit, interlude, etc), or live-duplicate tracks
    solo_rows = df[~df['is_multi']]
    not_songs = solo_rows['is_spoken'].astype(bool) | solo_rows['is_short'].astype(bool) | live_dupes(solo_rows)

    # Each subset drops tracks first, then reapplies the minimum-tracks floor
    subsets = {
        'all': solo,
        'no_filler': solos(df[~filler_flags(df)['is_filler']]),
        'no_zero': solos(df[df['popularity'] > 0]),
        'songs': solos(solo_rows[~not_songs]),
    }

    # Score-summary loop
    metrics = []
    for name, data in subsets.items():
        # year is the year-only model: newer song wins
        for feat in [*AUDIO, 'year']:
            table = score_groups(data, feat, ['uuid', 'genre'])
            metrics.append({'subset': name, 'feature': feat, **summarize(table)})
        print(f'Scored subset {name} with {len(data)} tracks.')

    pd.DataFrame(metrics).to_csv(RESULTS / 'single_feature.csv', index=False)


if __name__ == '__main__':
    main()
