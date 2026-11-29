import numpy as np
import pandas as pd
import pytest

from src.analysis.scoring import score_groups, score_pairs, summarize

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
