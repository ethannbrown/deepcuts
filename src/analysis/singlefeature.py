import pandas as pd

from config import AUDIO, DATASET, RESULTS
from src.analysis.pairs import score_groups, summarize
from src.analysis.sample import solos

COLS = ['uuid', 'year', 'popularity', *AUDIO, 'genre', 'is_multi']


def main() -> None:
    df = pd.read_parquet(DATASET, columns=COLS)

    solo = solos(df)

    if solo[COLS].isna().any().any():
        raise ValueError('Invalid dataset: essential columns contain null values.')

    if (solo.groupby('uuid', observed=True)['genre'].nunique() != 1).any():
        raise ValueError('Invalid dataset: must return one genre per artist.')

    metrics = []
    for feat in AUDIO:
        table = score_groups(solo, feat, ['uuid', 'genre'])
        metrics.append({'subset': 'all', 'feature': feat, **summarize(table)})

    pd.DataFrame(metrics).to_csv(RESULTS / 'singlefeature.csv', index=False)


if __name__ == '__main__':
    main()
