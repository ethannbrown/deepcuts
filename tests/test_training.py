import numpy as np
import pandas as pd
import pytest

from config import SEED
from src.analysis.training import sample_pairs, training_pairs

FEATS = ['loudness', 'energy']


# sample_pairs()
@pytest.fixture
def songs_df():
    # B and C tie on popularity, so 5 of the 6 pairs are usable
    return pd.DataFrame(
        {
            'title': ['Billie Jean', 'Thriller', 'Beat It', 'Human Nature'],
            'loudness': [-5.0, -7.0, -8.0, -11.0],
            'energy': [0.9, 0.6, 0.5, 0.2],
            'popularity': [50, 30, 30, 10],
        }
    )


def test_drops_pop_ties(songs_df):
    pairs = sample_pairs(songs_df, FEATS, rng=np.random.default_rng(SEED), max_pairs=100)
    assert len(pairs) == 5


def test_caps_pairs(songs_df):
    pairs = sample_pairs(songs_df, FEATS, rng=np.random.default_rng(SEED), max_pairs=2)
    assert len(pairs) == 2


def test_columns(songs_df):
    pairs = sample_pairs(songs_df, FEATS, rng=np.random.default_rng(SEED))
    assert pairs.columns.tolist() == ['loudness', 'energy', 'target']


def test_target_matches_pop_diff(songs_df):
    # Popularity as a feature shows each row's true direction
    pairs = sample_pairs(songs_df, ['popularity', *FEATS], rng=np.random.default_rng(SEED))
    assert (pairs['popularity'] != 0).all()
    assert pairs['target'].tolist() == (pairs['popularity'] > 0).astype(int).tolist()


def test_diffs_match_pairs(songs_df):
    pairs = sample_pairs(songs_df, ['popularity', *FEATS], rng=np.random.default_rng(SEED))
    signs = np.sign(pairs['popularity'].to_numpy())[:, None]
    oriented = sorted(map(tuple, pairs[FEATS].to_numpy() * signs))
    expected = [(2.0, 0.3), (3.0, 0.3), (3.0, 0.4), (4.0, 0.4), (6.0, 0.7)]  # AB, CD, AC, BD, AD
    np.testing.assert_allclose(oriented, expected)


def test_flips_both_ways():
    songs = pd.DataFrame({'loudness': np.arange(20.0), 'energy': np.arange(20.0), 'popularity': np.arange(20)})
    pairs = sample_pairs(songs, FEATS, rng=np.random.default_rng(SEED))
    assert set(pairs['target']) == {0, 1}


def test_same_seed_same_pairs(songs_df):
    first = sample_pairs(songs_df, FEATS, rng=np.random.default_rng(SEED), max_pairs=2)
    second = sample_pairs(songs_df, FEATS, rng=np.random.default_rng(SEED), max_pairs=2)
    pd.testing.assert_frame_equal(first, second)


def test_no_distinct_pops(songs_df):
    songs_df['popularity'] = 0
    pairs = sample_pairs(songs_df, FEATS, rng=np.random.default_rng(SEED))
    assert pairs.empty
    assert pairs.columns.tolist() == ['loudness', 'energy', 'target']


def test_one_song(songs_df):
    pairs = sample_pairs(songs_df.head(1), FEATS, rng=np.random.default_rng(SEED))
    assert pairs.empty
    assert pairs.columns.tolist() == ['loudness', 'energy', 'target']


def test_input_unchanged(songs_df):
    before = songs_df.copy()
    sample_pairs(songs_df, FEATS, rng=np.random.default_rng(SEED))
    pd.testing.assert_frame_equal(songs_df, before)


# training_pairs()
@pytest.fixture
def artists_df(songs_df):
    # MJ has 5 untied pairs and Drake has 1
    drake = pd.DataFrame(
        {
            'title': ['Hotline Bling', 'Headlines'],
            'loudness': [-6.0, -9.0],
            'energy': [0.6, 0.4],
            'popularity': [70, 40],
        }
    )
    return pd.concat([songs_df.assign(uuid='Michael Jackson'), drake.assign(uuid='Drake')], ignore_index=True)


def test_stacks_artists(artists_df):
    pairs = training_pairs(artists_df, FEATS, rng=np.random.default_rng(SEED))
    assert len(pairs) == 6


def test_caps_each_artist(artists_df):
    # The cap applies per artist, not to the total
    pairs = training_pairs(artists_df, FEATS, rng=np.random.default_rng(SEED), max_pairs=2)
    assert len(pairs) == 3


def test_no_cross_artist_pairs(artists_df):
    # A cross-artist pair would add a 7th row or an unexpected difference
    pairs = training_pairs(artists_df, ['popularity', *FEATS], rng=np.random.default_rng(SEED))
    signs = np.sign(pairs['popularity'].to_numpy())[:, None]
    oriented = sorted(map(tuple, pairs[FEATS].to_numpy() * signs))
    expected = [(2.0, 0.3), (3.0, 0.2), (3.0, 0.3), (3.0, 0.4), (4.0, 0.4), (6.0, 0.7)]  # Drake is (3.0, 0.2)
    np.testing.assert_allclose(oriented, expected)


def test_fresh_index(artists_df):
    pairs = training_pairs(artists_df, FEATS, rng=np.random.default_rng(SEED))
    assert pairs.index.tolist() == list(range(len(pairs)))


def test_skips_no_pair_artist(artists_df):
    artists_df.loc[artists_df['uuid'] == 'Drake', 'popularity'] = 0
    pairs = training_pairs(artists_df, FEATS, rng=np.random.default_rng(SEED))
    assert len(pairs) == 5
    assert pairs.columns.tolist() == ['loudness', 'energy', 'target']


def test_training_same_seed(artists_df):
    first = training_pairs(artists_df, FEATS, rng=np.random.default_rng(SEED))
    second = training_pairs(artists_df, FEATS, rng=np.random.default_rng(SEED))
    pd.testing.assert_frame_equal(first, second)
