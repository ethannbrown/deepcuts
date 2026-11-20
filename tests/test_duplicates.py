import pandas as pd

from src.analysis.sample import solo_sample
from src.audit.duplicates import pair_counts, title_key


def test_pair_counts():
    # Artist a: tracks 0 and 1 share a feature but differ in popularity, track 2 differs.
    # Artist b: tracks 3 and 4 share a feature and a popularity, so their pair is never scored.
    df = pd.DataFrame(
        {
            'uuid': ['a', 'a', 'a', 'b', 'b'],
            'loudness': [-5.0, -5.0, -7.0, -6.0, -6.0],
            'popularity': [10, 5, 5, 3, 3],
        }
    )
    total = pair_counts(df, [])
    assert total.loc['a'].tolist() == [3, 2]  # 3 pairs, 1 tied (tracks 1 and 2)
    assert total.loc['b'].tolist() == [1, 0]
    same = pair_counts(df, ['loudness'])
    assert same.loc['a'].tolist() == [1, 1]
    assert same.loc['b'].tolist() == [1, 0]


def test_title_key():
    titles = pd.Series(['Song', 'Song - 2011 Remaster', 'Song (Live)', 'Intro', 'Live Forever'])
    key = title_key(titles)
    assert key[0] == key[1] == 'song'
    assert key[[2, 3]].isna().all()
    assert key[4] == 'live forever'  # "live" only counts inside a label


def test_solo_sample():
    df = pd.DataFrame({'uuid': ['a'] * 5 + ['b'] * 5, 'is_multi': [False] * 5 + [False] * 4 + [True]})
    out = solo_sample(df, min_tracks=5)
    assert set(out['uuid']) == {'a'}
