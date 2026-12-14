import numpy as np
import pandas as pd
import pytest

from src.analysis.scoring import by_artist, compare, score_groups, score_pairs, summarize

COUNTS = ['correct', 'scored', 'ties']


# score_pairs()
def test_no_songs():
    assert score_pairs([], []) == (0, 0, 0)


def test_one_song():
    assert score_pairs([0.28], [47]) == (0, 0, 0)


def test_no_distinct_pops():
    assert score_pairs([0.28, 0.66, 0.82], [47, 47, 47]) == (0, 0, 0)


def test_full_feature_tie():
    assert score_pairs([0.28, 0.28, 0.28], [47, 70, 91]) == (0, 0, 3)
    assert score_pairs([0.28, 0.28, 0.28], [47, 47, 91]) == (0, 0, 2)


def test_no_ties():
    assert score_pairs([0.28, 0.66, 0.82], [47, 70, 91]) == (3, 3, 0)
    assert score_pairs([-44.9, -53.0, -31.4], [70, 47, 91]) == (3, 3, 0)  # Loudness (db)
    assert score_pairs([0.28, 0.66, 0.82], [47, 91, 70]) == (2, 3, 0)
    assert score_pairs([0.28, 0.66, 0.82], [70, 91, 47]) == (1, 3, 0)
    assert score_pairs([0.28, 0.66, 0.82], [91, 70, 47]) == (0, 3, 0)


def test_partial_pop_tie():
    assert score_pairs([0.28, 0.66, 0.82], [47, 47, 91]) == (2, 2, 0)
    assert score_pairs([0.28, 0.66, 0.82], [70, 91, 70]) == (1, 2, 0)
    assert score_pairs([0.28, 0.66, 0.82], [91, 91, 47]) == (0, 2, 0)


def test_partial_feat_tie():
    assert score_pairs([0.28, 0.28, 0.82], [47, 70, 91]) == (2, 2, 1)
    assert score_pairs([0.28, 0.28, 0.82], [47, 91, 70]) == (1, 2, 1)
    assert score_pairs([0.28, 0.28, 0.82], [91, 70, 47]) == (0, 2, 1)


def test_both_partial_ties():
    assert score_pairs([0.28, 0.28, 0.82], [47, 47, 91]) == (2, 2, 0)
    assert score_pairs([0.28, 0.28, 0.82], [47, 91, 91]) == (1, 1, 1)
    assert score_pairs([0.28, 0.28, 0.82], [47, 91, 47]) == (0, 1, 1)


def test_diff_lengths():
    with pytest.raises(ValueError):
        score_pairs([0.28, 0.66], [47, 70, 91])


# score_groups()
@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            'artist': ['Michael Jackson', 'Michael Jackson', 'Drake', 'Drake', 'Drake'],
            'genre': ['pop', 'pop', 'hip-hop', 'hip-hop', 'hip-hop'],
            'year': [1982, 1982, 2013, 2013, 2021],
            'loudness': [-10.3, -9.4, -5.4, -6.3, -7.0],
            'popularity': [61, 71, 52, 53, 69],
        }
    )


def test_score_groups_by_artist(sample_df):
    table = score_groups(sample_df, 'loudness', ['artist', 'genre']).set_index('artist')
    assert table.loc['Michael Jackson', COUNTS].tolist() == [1, 1, 0]
    assert table.loc['Drake', COUNTS].tolist() == [0, 3, 0]


def test_score_groups_with_year(sample_df):
    table = score_groups(sample_df, 'loudness', ['artist', 'genre', 'year']).set_index(['artist', 'year'])
    assert table.loc[('Michael Jackson', 1982), COUNTS].tolist() == [1, 1, 0]
    assert table.loc[('Drake', 2013), COUNTS].tolist() == [0, 1, 0]
    assert table.loc[('Drake', 2021), COUNTS].tolist() == [0, 0, 0]


# summarize()
@pytest.fixture
def summary_df():
    return pd.DataFrame({'uuid': ['A', 'B', 'C'], 'correct': [3, 1, 0], 'scored': [4, 2, 0], 'ties': [1, 0, 2]})


def test_summarize_counts(summary_df):
    result = summarize(summary_df)
    assert result['artists'] == 3
    assert result['kept'] == 2
    assert result['scored'] == 6


def test_summarize_accuracy(summary_df):
    result = summarize(summary_df)
    assert result['average'] == pytest.approx(0.625)
    assert result['pooled'] == pytest.approx(4 / 6)
    assert result['ties'] == pytest.approx(3 / 9)


def test_summarize_ci(summary_df):
    result = summarize(summary_df)
    assert result['ci_lower'] == pytest.approx(0.380)
    assert result['ci_upper'] == pytest.approx(0.870)


def test_summarize_one_kept_artist(summary_df):
    result = summarize(summary_df[summary_df['uuid'] != 'B'])
    assert result['kept'] == 1
    assert result['average'] == pytest.approx(0.75)
    assert np.isnan(result['ci_lower']) and np.isnan(result['ci_upper'])


# compare()
@pytest.fixture
def models_df():
    # Logreg beats single by 2, 2, 1, and 3 points across the four artists
    return pd.DataFrame(
        {
            'uuid': ['A', 'B', 'C', 'D'] * 2,
            'model': ['single'] * 4 + ['logreg'] * 4,
            'correct': [60, 50, 70, 55, 62, 52, 71, 58],
            'scored': [100] * 8,
        }
    )


def test_compare_difference(models_df):
    result = compare(models_df, 'logreg', 'single')
    assert result['kept'] == 4
    assert result['average'] == pytest.approx(0.02)


def test_compare_ci(models_df):
    # sd of (0.02, 0.02, 0.01, 0.03) is 0.00816, so the margin is 1.96 * 0.00816 / 2 = 0.0080
    result = compare(models_df, 'logreg', 'single')
    assert result['ci_lower'] == pytest.approx(0.0120, abs=1e-4)
    assert result['ci_upper'] == pytest.approx(0.0280, abs=1e-4)


def test_compare_order(models_df):
    result = compare(models_df, 'single', 'logreg')
    assert result['average'] == pytest.approx(-0.02)


def test_compare_drops_unpaired(models_df):
    # E has scored pairs under logreg only, so it can't be paired
    extra = pd.DataFrame({'uuid': ['E', 'E'], 'model': ['single', 'logreg'], 'correct': [0, 9], 'scored': [0, 10]})
    result = compare(pd.concat([models_df, extra]), 'logreg', 'single')
    assert result['kept'] == 4
    assert result['average'] == pytest.approx(0.02)


def test_compare_duplicate_artist(models_df):
    with pytest.raises(pd.errors.MergeError):
        compare(pd.concat([models_df, models_df.head(1)]), 'logreg', 'single')


# by_artist()
def test_by_artist_sums_years():
    table = pd.DataFrame(
        {
            'uuid': ['A', 'A', 'B'],
            'genre': ['pop', 'pop', 'rock'],
            'year': [2013, 2021, 1982],
            'correct': [1, 2, 0],
            'scored': [1, 3, 1],
            'ties': [0, 1, 2],
        }
    )
    result = by_artist(table).set_index('uuid')
    assert result.loc['A', COUNTS].tolist() == [3, 4, 1]
    assert result.loc['B', COUNTS].tolist() == [0, 1, 2]
    assert 'year' not in result.columns


def test_by_artist_one_row_unchanged():
    table = pd.DataFrame(
        {'uuid': ['A', 'B'], 'genre': ['pop', 'rock'], 'correct': [1, 0], 'scored': [2, 1], 'ties': [0, 3]}
    )
    pd.testing.assert_frame_equal(by_artist(table), table)
