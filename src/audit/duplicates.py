import pandas as pd

from config import AUDIO, DATASET, RESULTS
from src.analysis.sample import solo_sample
from src.prepare.text import GENERIC, base, in_label

# Versions kept on purpose as different audio
VERSIONS = in_label(r'\blive\b|remix|acoustic|\bdemo\b|re-?record|taylor.s\s+version')


def pair_counts(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per artist, pairs of tracks that share every column in keys"""

    def pairs(cols: list[str]) -> pd.Series:
        n = df.groupby(cols, observed=True, dropna=False).size()
        return (n * (n - 1) // 2).groupby(level='uuid', observed=True).sum()

    every = pairs(['uuid', *keys])
    tied = pairs(['uuid', *keys, 'popularity'])
    return pd.DataFrame({'pairs': every, 'scored': every - tied})


def title_key(titles: pd.Series) -> pd.Series:
    """Title with every label stripped"""
    key = titles.map(base)
    excluded = titles.fillna('').str.contains(VERSIONS) | key.str.match(GENERIC) | (key == '')
    return key.mask(excluded)


def main() -> None:
    cols = ['uuid', 'trackID', 'title', 'popularity', 'is_multi', *AUDIO]
    df = solo_sample(pd.read_parquet(DATASET, columns=cols))
    print(f'Audited {len(df):,} solo tracks from {df["uuid"].nunique():,} artists')

    total = pair_counts(df, [])
    audio = pair_counts(df, AUDIO)
    titled = df.assign(key=title_key(df['title'])).dropna(subset=['key'])
    title = pair_counts(titled, ['key']).reindex(total.index, fill_value=0)

    out = pd.concat({'total': total, 'audio': audio, 'title': title}, axis=1)
    out.columns = [f'{group}_{kind}' for group, kind in out.columns]
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / 'duplicate_audit.csv')

    sums = out.sum()
    for group in ['audio', 'title']:
        share = sums[f'{group}_scored'] / sums['total_scored']
        artists = (out[f'{group}_scored'] / out['total_scored'] >= 0.1).mean()
        print(
            f'{group.capitalize()} duplicates: {sums[f"{group}_scored"]:,} of {sums["total_scored"]:,} scored pairs '
            f'({share:.2%}); {artists:.1%} of artists have 10% or more of their pairs flagged'
        )

    # Examples for the write-up
    dupes = df[df.duplicated(['uuid', *AUDIO], keep=False)].sort_values(['uuid', *AUDIO])
    print(dupes[['uuid', 'title', 'popularity']].head(12).to_string(index=False))
    same = titled[titled.duplicated(['uuid', 'key'], keep=False)].sort_values(['uuid', 'key'])
    print(same[['uuid', 'title', 'popularity']].head(12).to_string(index=False))


if __name__ == '__main__':
    main()
