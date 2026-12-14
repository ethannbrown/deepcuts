import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from config import AUDIO, DATASET, MAX_PAIRS, RESULTS, SEED
from src.analysis.flags import filler_flags, live_dupes
from src.analysis.sample import solos
from src.analysis.scoring import by_artist, compare, score_groups, summarize
from src.analysis.training import training_pairs

ARTIST = ['uuid', 'genre']
COLS = ['uuid', 'title', 'year', 'popularity', *AUDIO, 'genre', 'is_multi', 'is_short', 'is_spoken']


def cross_validate(solo: pd.DataFrame, max_pairs: int, group: list[str]) -> tuple[list[dict], list[dict]]:
    """Score the three models over 5 artist-grouped folds; return metric rows and parameter rows.

    Test pairs are formed within `group` (e.g., artist and release year), then summed per artist.
    """
    rng = np.random.default_rng(SEED)

    # Train/test split with GroupKFold
    tables = []
    params = []
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, te) in enumerate(gkf.split(solo, groups=solo['uuid'])):
        train, test = solo.iloc[tr].copy(), solo.iloc[te].copy()

        # Feature scaling (e.g., -60 < loudness < 0)
        scaler = StandardScaler().fit(train[AUDIO])
        train[AUDIO] = scaler.transform(train[AUDIO])
        test[AUDIO] = scaler.transform(test[AUDIO])

        # Feature signs and best single feature
        averages = {feat: summarize(score_groups(train, feat, ['uuid', 'genre']))['average'] for feat in AUDIO}
        sign = {feat: (1 if averages[feat] >= 0.5 else -1) for feat in AUDIO}
        best = max(averages, key=lambda feat: abs(averages[feat] - 0.5))

        # Logistic regression
        pairs = training_pairs(train, AUDIO, rng, max_pairs)
        model = LogisticRegression(fit_intercept=False).fit(pairs[AUDIO], pairs['target'])
        w = model.coef_[0]

        # Save model parameters
        for i, feat in enumerate(AUDIO):
            params.append(
                {
                    'fold': fold + 1,
                    'feature': feat,
                    'average': averages[feat],
                    'sign': sign[feat],
                    'weight': w[i],
                    'best': feat == best,
                }
            )

        # Score on test data
        X = test[AUDIO].to_numpy()
        test['single'] = sign[best] * test[best]
        test['unweighted'] = X @ np.array([sign[feat] for feat in AUDIO])
        test['logreg'] = X @ w

        for col in ['single', 'unweighted', 'logreg']:
            table = by_artist(score_groups(test, col, group))
            tables.append(table.assign(fold=fold + 1, model=col))

    full = pd.concat(tables, ignore_index=True)
    metrics = [{'model': m, **summarize(t)} for m, t in full.groupby('model')]

    # logreg - single >= 1 to beat the baseline
    for a, b in [('unweighted', 'single'), ('logreg', 'unweighted'), ('logreg', 'single')]:
        metrics.append({'model': f'{a} - {b}', **compare(full, a, b)})

    return metrics, params


def main() -> None:
    # Load and validate dataset
    df = pd.read_parquet(DATASET, columns=COLS)
    solo = solos(df)

    if solo[COLS].isna().any().any():
        raise ValueError('Invalid dataset: essential columns contain null values.')

    if (solo.groupby('uuid', observed=True)['genre'].nunique() != 1).any():
        raise ValueError('Invalid dataset: must return one genre per artist.')

    # Each run drops tracks first, then reapplies the minimum-tracks floor
    no_filler = solos(df[~filler_flags(df)['is_filler']])

    # songs: no spoken, short, or live-duplicate tracks
    solo_rows = df[~df['is_multi']]
    not_songs = solo_rows['is_spoken'].astype(bool) | solo_rows['is_short'].astype(bool) | live_dupes(solo_rows)
    songs = solos(solo_rows[~not_songs])
    runs = {
        'base': (solo, MAX_PAIRS, ARTIST),
        'M=50': (solo, 50, ARTIST),
        'M=200': (solo, 200, ARTIST),
        'no_filler': (no_filler, MAX_PAIRS, ARTIST),
        'songs': (songs, MAX_PAIRS, ARTIST),
        'same_year': (songs, MAX_PAIRS, [*ARTIST, 'year']),
    }

    metrics, params = [], []
    for name, (data, max_pairs, group) in runs.items():
        run_metrics, run_params = cross_validate(data, max_pairs, group)
        metrics += [{'run': name, **row} for row in run_metrics]
        params += [{'run': name, **row} for row in run_params]
        print(f'Finished run {name} with {data["uuid"].nunique()} artists.')

    pd.DataFrame(metrics).to_csv(RESULTS / 'model_comparison.csv', index=False)
    pd.DataFrame(params).to_csv(RESULTS / 'model_params.csv', index=False)


if __name__ == '__main__':
    main()
