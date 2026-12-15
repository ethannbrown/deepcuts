import numpy as np
import pandas as pd
import pytest

from config import SEED
from src.audit.years import first_year, pick_tracks, summarize_years


# pick_tracks()
@pytest.fixture
def songs_df():
    # Drake's top track is clear; Adele has one popularity value, so she can't be sampled
    return pd.DataFrame(
        {
            'uuid': ['Drake', 'Drake', 'Drake', 'Adele', 'Adele'],
            'title': ['Hotline Bling', 'Headlines', 'Started', 'Hello', 'Skyfall'],
            'popularity': [80, 60, 40, 50, 50],
        }
    )


def test_pick_one_top_one_other(songs_df):
    picks = pick_tracks(songs_df, n_artists=5, rng=np.random.default_rng(SEED))
    assert picks['uuid'].tolist() == ['Drake', 'Drake']
    assert picks['group'].tolist() == ['top', 'other']
    assert picks.loc[0, 'title'] == 'Hotline Bling'
    assert picks.loc[1, 'title'] in {'Headlines', 'Started'}


def test_pick_top_tie_is_a_top(songs_df):
    songs_df.loc[1, 'popularity'] = 80
    picks = pick_tracks(songs_df, n_artists=5, rng=np.random.default_rng(SEED))
    assert picks.loc[0, 'popularity'] == 80
    assert picks.loc[0, 'title'] != picks.loc[1, 'title']


def test_pick_same_seed(songs_df):
    first = pick_tracks(songs_df, n_artists=5, rng=np.random.default_rng(SEED))
    second = pick_tracks(songs_df, n_artists=5, rng=np.random.default_rng(SEED))
    pd.testing.assert_frame_equal(first, second)


# first_year()
def test_first_year_earliest():
    response = {'recordings': [{'first-release-date': '1995-06-16'}, {'first-release-date': '1982-11-30'}]}
    assert first_year(response) == 1982


def test_first_year_missing():
    assert np.isnan(first_year({}))
    assert np.isnan(first_year({'recordings': [{'title': 'Beat It'}, {'first-release-date': ''}]}))


# summarize_years()
@pytest.fixture
def tracks_df():
    # A: top misdated by 13 (a reissue), other right. B: both right. C: top off by 1, other not found
    return pd.DataFrame(
        {
            'uuid': ['A', 'A', 'B', 'B', 'C', 'C'],
            'group': ['top', 'other'] * 3,
            'year': [1995, 1982, 2010, 2008, 2016, 2001],
            'mb_year': [1982, 1982, 2010, 2008, 2015, np.nan],
        }
    )


def test_summarize_years_shares(tracks_df):
    summary = summarize_years(tracks_df).set_index(['group', 'measure'])
    assert summary.loc[('top', 'found'), 'share'] == pytest.approx(1.0)
    assert summary.loc[('other', 'found'), 'share'] == pytest.approx(2 / 3)
    assert summary.loc[('top', 'misdated'), 'share'] == pytest.approx(2 / 3)
    assert summary.loc[('other', 'misdated'), 'share'] == pytest.approx(0.0)
    assert summary.loc[('top', 'gap_1'), 'share'] == pytest.approx(1 / 3)
    assert summary.loc[('top', 'gap_2+'), 'share'] == pytest.approx(1 / 3)


def test_summarize_years_paired(tracks_df):
    # Only A and B have both tracks dated: differences 1 and 0
    paired = summarize_years(tracks_df).set_index(['group', 'measure']).loc[('top - other', 'misdated')]
    assert paired['n'] == 2
    assert paired['share'] == pytest.approx(0.5)
