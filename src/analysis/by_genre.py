import pandas as pd

from config import AUDIO, DATASET, RESULTS
from src.analysis.flags import live_dupes
from src.analysis.sample import solos
from src.analysis.scoring import score_groups, summarize

COLS = ['uuid', 'title', 'popularity', *AUDIO, 'genre', 'is_multi', 'is_short', 'is_spoken']


def main() -> None:
    # Load and validate dataset
    df = pd.read_parquet(DATASET, columns=COLS)
    solo = solos(df)

    if solo[COLS].isna().any().any():
        raise ValueError('Invalid dataset: essential columns contain null values.')

    if (solo.groupby('uuid', observed=True)['genre'].nunique() != 1).any():
        raise ValueError('Invalid dataset: must return one genre per artist.')

    # songs: no spoken, short, or live-duplicate tracks
    solo_rows = df[~df['is_multi']]
    not_songs = solo_rows['is_spoken'].astype(bool) | solo_rows['is_short'].astype(bool) | live_dupes(solo_rows)
    songs = solos(solo_rows[~not_songs])

    # Feature metrics averaged within each genre
    rows = []
    for feat in AUDIO:
        table = score_groups(songs, feat, ['uuid', 'genre'])
        for genre, group in table.groupby('genre', observed=True):
            rows.append({'genre': genre, 'feature': feat, **summarize(group)})

    pd.DataFrame(rows).to_csv(RESULTS / 'by_genre.csv', index=False)
    print(f'Wrote {len(rows)} rows for {songs["genre"].nunique()} genres.')


if __name__ == '__main__':
    main()
