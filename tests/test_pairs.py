import pytest

from src.analysis.pairs import score_pairs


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
    assert score_pairs([-44, -53, -31], [70, 47, 91]) == (3, 3, 0)  # Loudness (db)
    assert score_pairs([0.28, 0.66, 0.82], [47, 91, 70]) == (2, 3, 0)
    assert score_pairs([0.28, 0.66, 0.82], [70, 91, 47]) == (1, 3, 0)
    assert score_pairs([0.28, 0.66, 0.82], [91, 70, 47]) == (0, 3, 0)


def test_partial_pop_tie():
    assert score_pairs([0.28, 0.66, 0.82], [47, 47, 91]) == (2, 2, 0)
    assert score_pairs([0.28, 0.66, 0.82], [70, 91, 70]) == (1, 2, 0)
    assert score_pairs([0.28, 0.66, 0.82], [91, 91, 47]) == (0, 2, 0)


def test_partial_feature_tie():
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
