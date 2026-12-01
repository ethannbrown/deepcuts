import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from config import AUDIO, DATASET, RESULTS, SEED
from src.analysis.sample import solos
from src.analysis.scoring import compare, score_groups, summarize
from src.analysis.training import training_pairs

COLS = ['uuid', 'popularity', *AUDIO, 'genre', 'is_multi']


def main() -> None:
    # Load and validate dataset
    df = pd.read_parquet(DATASET, columns=COLS)
    solo = solos(df)

    if solo[COLS].isna().any().any():
        raise ValueError('Invalid dataset: essential columns contain null values.')

    if (solo.groupby('uuid', observed=True)['genre'].nunique() != 1).any():
        raise ValueError('Invalid dataset: must return one genre per artist.')

    # Initialize rng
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
        pairs = training_pairs(train, AUDIO, rng)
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
            table = score_groups(test, col, ['uuid', 'genre'])
            tables.append(table.assign(fold=fold + 1, model=col))

    full = pd.concat(tables, ignore_index=True)
    metrics = [{'model': m, **summarize(t)} for m, t in full.groupby('model')]

    # Paired differences; logreg - single >= 1 to beat the baseline
    for a, b in [('unweighted', 'single'), ('logreg', 'unweighted'), ('logreg', 'single')]:
        metrics.append({'model': f'{a} - {b}', **compare(full, a, b)})

    pd.DataFrame(metrics).to_csv(RESULTS / 'model_comparison.csv', index=False)
    pd.DataFrame(params).to_csv(RESULTS / 'model_params.csv', index=False)
    print(f'Compared 3 models over {full["uuid"].nunique()} artists.')


if __name__ == '__main__':
    main()
