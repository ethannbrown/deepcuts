import pandas as pd

from config import AUDIO, DATASET, RESULTS
from src.analysis.flags import filler_flags
from src.analysis.pairs import score_groups, summarize
from src.analysis.sample import solos

# Checked for nulls; title can be missing (filler_flags treats it as empty)
COLS = ['uuid', 'title', 'year', 'popularity', *AUDIO, 'genre', 'is_multi', 'is_short', 'is_spoken']


def main() -> None:
    df = pd.read_parquet(DATASET, columns=COLS)
    solo = solos(df)

    if solo[COLS].isna().any().any():
        raise ValueError('Invalid dataset: essential columns contain null values.')

    if (solo.groupby('uuid', observed=True)['genre'].nunique() != 1).any():
        raise ValueError('Invalid dataset: must return one genre per artist.')

    # Each subset drops tracks first, then reapplies the minimum-tracks floor
    subsets = {
        'all': solo,
        'no_filler': solos(df[~filler_flags(df)['is_filler']]),
        'no_zero': solos(df[df['popularity'] > 0]),
    }

    metrics = []
    for name, data in subsets.items():
        for feat in AUDIO:
            table = score_groups(data, feat, ['uuid', 'genre'])
            metrics.append({'subset': name, 'feature': feat, **summarize(table)})
        print(f'Scored subset {name} with {len(data)} tracks.')

    pd.DataFrame(metrics).to_csv(RESULTS / 'single_feature.csv', index=False)


if __name__ == '__main__':
    main()
