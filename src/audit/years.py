import json
import time

import numpy as np
import pandas as pd
import requests

from config import DATASET, MUSICBRAINZ, RESULTS, SEED
from src.analysis.flags import live_dupes
from src.analysis.sample import solos

N_ARTISTS = 2000
URL = 'https://musicbrainz.org/ws/2/isrc/{}'
HEADERS = {'User-Agent': 'deepcuts-research/0.1 (one-off date check)'}


def pick_tracks(df: pd.DataFrame, n_artists: int, rng: np.random.Generator) -> pd.DataFrame:
    """Each sampled artist's most popular track and one random other track, labeled by group."""
    varied = df.groupby('uuid', observed=True)['popularity'].transform('nunique') >= 2
    pool = df[varied]
    artists = rng.choice(pool['uuid'].unique(), size=min(n_artists, pool['uuid'].nunique()), replace=False)

    rows = []
    for uuid in artists:
        songs = pool[pool['uuid'] == uuid]
        tops = songs.index[songs['popularity'] == songs['popularity'].max()]
        top = rng.choice(tops)
        other = rng.choice(songs.index.drop(top))
        rows += [{'idx': top, 'group': 'top'}, {'idx': other, 'group': 'other'}]

    picks = pd.DataFrame(rows)
    return df.loc[picks['idx']].assign(group=picks['group'].to_numpy()).reset_index(drop=True)


def first_year(response: dict) -> float:
    """Earliest first-release year among an ISRC's recordings, or NaN if none is given."""
    years = [
        int(rec['first-release-date'][:4])
        for rec in response.get('recordings', [])
        if rec.get('first-release-date', '')[:4].isdigit()
    ]
    return float(min(years)) if years else np.nan


def proportion(hits: pd.Series) -> dict:
    """Share of True values with a 95% normal-approximation CI."""
    n, p = len(hits), hits.mean()
    moe = 1.96 * np.sqrt(p * (1 - p) / n) if n else np.nan
    return {'n': n, 'share': p, 'ci_lower': p - moe, 'ci_upper': p + moe}


def summarize_years(tracks: pd.DataFrame) -> pd.DataFrame:
    """Coverage, misdated share, and gap groups per group, plus the paired top-minus-other difference."""
    rows = []
    for group, g in tracks.groupby('group'):
        found = g[g['mb_year'].notna()]
        gap = found['year'] - found['mb_year']
        rows.append({'group': group, 'measure': 'found', **proportion(g['mb_year'].notna())})
        rows.append({'group': group, 'measure': 'misdated', **proportion(gap != 0)})
        for name, mask in [('gap_0', gap == 0), ('gap_1', gap == 1), ('gap_2+', gap >= 2), ('gap_negative', gap < 0)]:
            rows.append({'group': group, 'measure': name, **proportion(mask)})

    # Artists with both tracks dated, so each artist is compared with themselves
    dated = tracks[tracks['mb_year'].notna()].assign(misdated=lambda d: (d['year'] != d['mb_year']).astype(int))
    both = dated.pivot_table(index='uuid', columns='group', values='misdated', observed=True).dropna()
    diff = both['top'] - both['other'] if len(both) else pd.Series(dtype=float)
    n, mean = len(diff), diff.mean()
    moe = 1.96 * np.std(diff, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    rows.append({'group': 'top - other', 'measure': 'misdated', 'n': n, 'share': mean,
                 'ci_lower': mean - moe, 'ci_upper': mean + moe})
    return pd.DataFrame(rows)


def fetch(isrc: str) -> dict:
    """One MusicBrainz ISRC lookup, retried on rate limits, server errors, and dropped connections."""
    for attempt in range(6):
        try:
            resp = requests.get(URL.format(isrc), params={'fmt': 'json'}, headers=HEADERS, timeout=30)
            if resp.status_code < 500:
                body = resp.json() if resp.status_code == 200 else {}
                return {'isrc': isrc, 'status': resp.status_code, 'response': body}
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))

    # Never save a failed lookup as "not found"; stopping lets a rerun resume and try again
    raise RuntimeError(f'MusicBrainz lookup for {isrc} failed after 6 attempts.')


def main() -> None:
    cols = ['uuid', 'title', 'isrc', 'year', 'popularity', 'liveness', 'is_multi', 'is_short', 'is_spoken']
    df = pd.read_parquet(DATASET, columns=cols)

    # songs sample: no spoken, short, or live-duplicate tracks, floor reapplied
    solo_rows = df[~df['is_multi']]
    not_songs = solo_rows['is_spoken'].astype(bool) | solo_rows['is_short'].astype(bool) | live_dupes(solo_rows)
    songs = solos(solo_rows[~not_songs])

    tracks = pick_tracks(songs, N_ARTISTS, np.random.default_rng(SEED))

    # Some ISRCs are stored in lowercase; the code itself is case-insensitive
    tracks['isrc'] = tracks['isrc'].str.upper()
    valid = tracks['isrc'].fillna('').str.len() == 12
    print(f'Picked {len(tracks)} tracks; skipping {int((~valid).sum())} with a missing or malformed ISRC.')

    # Raw responses are append-only, so a crash resumes where it stopped
    done = {}
    if MUSICBRAINZ.exists():
        with MUSICBRAINZ.open() as f:
            done = {line['isrc']: line for line in map(json.loads, f)}
    todo = [isrc for isrc in tracks.loc[valid, 'isrc'].unique() if isrc not in done]
    print(f'Looking up {len(todo)} ISRCs ({len(done)} already saved).')

    with MUSICBRAINZ.open('a') as f:
        for k, isrc in enumerate(todo, 1):
            line = fetch(isrc)
            f.write(json.dumps(line) + '\n')
            f.flush()
            done[isrc] = line
            if k % 250 == 0:
                print(f'Looked up {k} of {len(todo)}.')
            time.sleep(1.5)

    # MusicBrainz rejects some 12-character ISRCs as invalid (400); they're skipped like malformed ones
    rejected = tracks['isrc'].map(lambda isrc: done.get(isrc, {}).get('status') == 400)
    print(f'Skipping {int(rejected.sum())} ISRCs that MusicBrainz rejected as invalid.')
    tracks = tracks[valid & ~rejected].copy()
    tracks['mb_year'] = tracks['isrc'].map(lambda isrc: first_year(done[isrc]['response']))
    summarize_years(tracks).to_csv(RESULTS / 'year_audit.csv', index=False)
    print(f'Dated {int(tracks["mb_year"].notna().sum())} of {len(tracks)} tracks.')


if __name__ == '__main__':
    main()
