import numpy as np
import pandas as pd

from config import AUDIO, DATASET, RESULTS, SEED
from src.analysis.permute import grouped_shuffle, summarize_null
from src.analysis.sample import solos
from src.analysis.scoring import score_groups, summarize

B = 20
COLS = ['uuid', 'year', 'popularity', *AUDIO, 'genre', 'is_multi']


def main() -> None:
    # Load and validate dataset
    df = pd.read_parquet(DATASET, columns=COLS)
    solo = solos(df)

    if solo[COLS].isna().any().any():
        raise ValueError('Invalid dataset: essential columns contain null values.')

    if (solo.groupby('uuid', observed=True)['genre'].nunique() != 1).any():
        raise ValueError('Invalid dataset: must return one genre per artist.')

    # Unfiltered results (incl. live tracks, spoken tracks, etc.)
    obs = pd.read_csv(RESULTS / 'single_feature.csv')
    obs = obs[obs['subset'] == 'all']

    # Permute and score
    rng = np.random.default_rng(SEED)
    shuffles = []
    for b in range(B):
        shuffled = grouped_shuffle(solo, group='uuid', col='popularity', rng=rng)
        for feat in AUDIO:
            table = score_groups(shuffled, feat, ['uuid', 'genre'])
            metrics = summarize(table)
            shuffles.append({'shuffle': b, 'feature': feat, 'average': metrics['average'], 'pooled': metrics['pooled']})
        print(f'Shuffle {b + 1} of {B} complete.')

    # Save tables for comparison
    summary = summarize_null(pd.DataFrame(shuffles), obs)
    summary.to_csv(RESULTS / 'permutations.csv', index=False)
    print(f'{summary["passed"].sum()} of {len(summary)} features pass.')


if __name__ == '__main__':
    main()
