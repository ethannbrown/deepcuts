import numpy as np
import pandas as pd
import pytest

from config import SEED
from src.analysis.permute import grouped_shuffle, summarize_null


# grouped_shuffle()
@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            'uuid': ['Michael Jackson', 'Michael Jackson', 'Michael Jackson', 'Drake', 'Drake', 'Drake'],
            'loudness': [-10.3, -9.4, -8.1, -5.4, -6.3, -7.0],
            'popularity': [61, 71, 80, 52, 53, 69],
        }
    )


def test_same_values_per_group(sample_df):
    shuffled = grouped_shuffle(sample_df, group='uuid', col='popularity', rng=np.random.default_rng(SEED))
    assert sorted(shuffled.loc[shuffled['uuid'] == 'Michael Jackson', 'popularity']) == [61, 71, 80]
    assert sorted(shuffled.loc[shuffled['uuid'] == 'Drake', 'popularity']) == [52, 53, 69]


def test_values_stay_in_group(sample_df):
    rng = np.random.default_rng(SEED)
    for _ in range(50):
        shuffled = grouped_shuffle(sample_df, group='uuid', col='popularity', rng=rng)
        assert set(shuffled.loc[shuffled['uuid'] == 'Drake', 'popularity']) == {52, 53, 69}


def test_other_columns_unchanged(sample_df):
    shuffled = grouped_shuffle(sample_df, group='uuid', col='popularity', rng=np.random.default_rng(SEED))
    pd.testing.assert_frame_equal(shuffled[['uuid', 'loudness']], sample_df[['uuid', 'loudness']])


def test_input_unchanged(sample_df):
    before = sample_df.copy()
    grouped_shuffle(sample_df, group='uuid', col='popularity', rng=np.random.default_rng(SEED))
    pd.testing.assert_frame_equal(sample_df, before)


def test_same_seed_same_shuffle(sample_df):
    first = grouped_shuffle(sample_df, group='uuid', col='popularity', rng=np.random.default_rng(SEED))
    second = grouped_shuffle(sample_df, group='uuid', col='popularity', rng=np.random.default_rng(SEED))
    assert first['popularity'].tolist() == second['popularity'].tolist()


def test_shared_generator_moves_on(sample_df):
    rng = np.random.default_rng(SEED)
    orders = {
        tuple(grouped_shuffle(sample_df, group='uuid', col='popularity', rng=rng)['popularity']) for _ in range(20)
    }
    assert len(orders) > 1


def test_other_column(sample_df):
    shuffled = grouped_shuffle(sample_df, group='uuid', col='loudness', rng=np.random.default_rng(SEED))
    assert shuffled['popularity'].tolist() == sample_df['popularity'].tolist()
    assert sorted(shuffled.loc[shuffled['uuid'] == 'Drake', 'loudness']) == [-7.0, -6.3, -5.4]


# summarize_null()
@pytest.fixture
def shuffles_df():
    return pd.DataFrame(
        {
            'shuffle': [0, 0, 1, 1],
            'feature': ['loudness', 'tempo', 'loudness', 'tempo'],
            'average': [0.49, 0.60, 0.51, 0.62],
            'pooled': [0.495, 0.55, 0.505, 0.56],
        }
    )


@pytest.fixture
def observed_df():
    return pd.DataFrame({'subset': ['all', 'all'], 'feature': ['tempo', 'loudness'], 'average': [0.70, 0.53]})


def test_summarize_null_stats(shuffles_df, observed_df):
    summary = summarize_null(shuffles_df, observed_df).set_index('feature')
    assert summary.loc['loudness', 'null_mean'] == pytest.approx(0.50)
    assert summary.loc['loudness', 'null_sd'] == pytest.approx(0.01 * np.sqrt(2))
    assert summary.loc['loudness', ['null_min', 'null_max']].tolist() == pytest.approx([0.49, 0.51])
    assert summary.loc['tempo', 'null_pooled'] == pytest.approx(0.555)


def test_summarize_null_z(shuffles_df, observed_df):
    # z uses pooled. Tempo: (0.555 - 0.5) / (0.00707 / sqrt(2)) = 11, far outside 3
    summary = summarize_null(shuffles_df, observed_df).set_index('feature')
    assert summary.loc['loudness', 'z'] == pytest.approx(0.0)
    assert summary.loc['tempo', 'z'] == pytest.approx(11.0)
    assert summary['passed'].tolist() == [True, False]


def test_summarize_null_effect(shuffles_df, observed_df):
    summary = summarize_null(shuffles_df, observed_df).set_index('feature')
    assert summary.loc['loudness', 'obs_average'] == pytest.approx(0.53)
    assert summary.loc['loudness', 'effect'] == pytest.approx(0.03)
    assert summary.loc['tempo', 'effect'] == pytest.approx(0.09)


def test_summarize_null_duplicate_observed(shuffles_df, observed_df):
    with pytest.raises(pd.errors.MergeError):
        summarize_null(shuffles_df, pd.concat([observed_df, observed_df]))
