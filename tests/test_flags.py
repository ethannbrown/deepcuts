import pandas as pd

from src.analysis.flags import filler_flags, live_dupes


def test_filler_flags():
    df = pd.DataFrame(
        {
            'title': ['Song', 'Song (Live)', 'Canção - Ao Vivo', 'Live Forever', 'Song - Remix', 'Talk', 'Jam'],
            'liveness': [0.1, 0.9, 0.2, 0.1, 0.1, 0.1, 0.95],
            'is_spoken': [False, False, False, False, False, True, False],
            'is_short': [False] * 7,
        }
    )
    flags = filler_flags(df)
    assert flags['is_version'].tolist() == [False, True, True, False, True, False, False]
    assert flags['is_live'].tolist() == [False, True, False, False, False, False, True]
    assert flags['is_filler'].tolist() == [False, True, True, False, True, True, True]


def test_live_dupes():
    df = pd.DataFrame(
        {
            'uuid': ['Amy'] * 5 + ['Common'] * 2,
            'title': ['Valerie', 'Valerie - Live', 'Rehab', 'Rehab (Remix)', 'Tears Dry (Live)', 'The Food', 'Go!'],
            'liveness': [0.1, 0.9, 0.1, 0.1, 0.9, 0.95, 0.1],
        }
    )
    # The Food is live by liveness alone and has no studio version, so it stays
    assert live_dupes(df).tolist() == [False, True, False, False, False, False, False]


def test_live_dupes_same_title_other_artist():
    df = pd.DataFrame({'uuid': ['Amy', 'Common'], 'title': ['Valerie', 'Valerie (Live)'], 'liveness': [0.1, 0.9]})
    assert live_dupes(df).tolist() == [False, False]


def test_live_dupes_all_live():
    # Two live takes of one song and no studio version: neither is a duplicate
    df = pd.DataFrame(
        {'uuid': ['Amy', 'Amy'], 'title': ['Valerie (Live)', 'Valerie - Ao Vivo'], 'liveness': [0.9, 0.2]}
    )
    assert live_dupes(df).tolist() == [False, False]


def test_live_dupes_index_kept():
    df = pd.DataFrame(
        {'uuid': ['Amy', 'Amy'], 'title': ['Valerie', 'Valerie (Live)'], 'liveness': [0.1, 0.9]}, index=[7, 3]
    )
    assert live_dupes(df).index.tolist() == [7, 3]
