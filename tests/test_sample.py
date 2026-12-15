import pandas as pd

from src.analysis.sample import solos, songs


def test_solos_drops_multi_then_applies_floor():
    df = pd.DataFrame({'uuid': ['A', 'A', 'B', 'B'], 'is_multi': [False, False, False, True]})
    assert solos(df, min_tracks=2).index.tolist() == [0, 1]


def test_songs_drops_each_kind_of_non_song():
    df = pd.DataFrame(
        {
            'uuid': ['A'] * 6,
            'title': ['One', 'Two', 'Skit', 'Talk', 'One (Live)', 'Duet'],
            'liveness': [0.1] * 6,
            'is_multi': [False] * 5 + [True],
            'is_short': [False, False, True, False, False, False],
            'is_spoken': [False, False, False, True, False, False],
        }
    )
    assert songs(df, min_tracks=2).index.tolist() == [0, 1]


def test_songs_reapplies_floor_after_dropping():
    df = pd.DataFrame(
        {
            'uuid': ['A', 'A', 'B', 'B'],
            'title': ['One', 'Two', 'Song', 'Skit'],
            'liveness': [0.1] * 4,
            'is_multi': [False] * 4,
            'is_short': [False, False, False, True],
            'is_spoken': [False] * 4,
        }
    )
    assert songs(df, min_tracks=2)['uuid'].unique().tolist() == ['A']
