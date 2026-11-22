import pandas as pd

from src.analysis.flags import filler_flags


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
