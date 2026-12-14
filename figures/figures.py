import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ARTISTS, AUDIO, DATASET, FIGURES, IDS, RESULTS
from src.analysis.flags import live_dupes
from src.analysis.sample import solos
from src.analysis.scoring import score_pairs

ARTIST = 'Drake'

# Defining colors for consistency throughout
MORE = '#B22222'  # firebrick: associated with "higher" (e.g., > 50%)
LESS = '#4682B4'  # steel blue: associated with "lower" (e.g., < 50%)
ACCENT = '#228B22'  # forest green: represents the performance of the leading model
NEUTRAL = '#9A9A9A'  # reference rows and misc. labeling
INK = '#222222'  # primary text
SOFT = '#6B6B6B'  # secondary text
HALO = [pe.withStroke(linewidth=3, foreground='white')]  # for label readability

MODELS = [
    ('logreg', 'logistic model', '10 features w/ learned weights', ACCENT),
    ('unweighted', 'equal-weight sum', '10 features w/o learned weights', NEUTRAL),
    ('single', '{best} alone', 'best single feature', NEUTRAL),
]


def style() -> None:
    """Shared fonts and title placement for every figure."""
    plt.rcParams.update(
        {
            'font.family': 'sans-serif',
            'font.sans-serif': ['Avenir Next', 'Helvetica Neue', 'Arial', 'DejaVu Sans'],
            'font.size': 11,
            'axes.titlesize': 14,
            'axes.titleweight': 'demibold',
            'axes.titlelocation': 'left',
        }
    )


def clean(ax: plt.Axes) -> None:
    """Set formatting for the bottom axis."""
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(NEUTRAL)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', colors=SOFT)


def direction(lower: float, upper: float) -> str:
    """Color a CI for application in model and feature comparison."""
    if lower > 50:
        return MORE
    if upper < 50:
        return LESS
    return NEUTRAL


def stem(ax: plt.Axes, x: float, y: float, lower: float, upper: float, color: str, lw: float = 6, ms: float = 11):
    """Format stems for lollipop visualizations."""
    ax.hlines(y, 50, x, color=color, lw=lw, alpha=0.35, capstyle='round')
    ax.hlines(y, lower, upper, color=color, lw=2)
    ax.plot(x, y, 'o', color=color, ms=ms, mec='white', mew=1.5, zorder=3)


def as_percent(table: pd.DataFrame) -> pd.DataFrame:
    """Convert accuracy columns from shares to percentages."""
    cols = ['average', 'ci_lower', 'ci_upper']
    return table.assign(**{col: table[col] * 100 for col in cols})


def fig_models(comparison: pd.DataFrame, params: pd.DataFrame) -> plt.Figure:
    """Full model comparison against a random guessing baseline (50%)."""
    best = params[(params['run'] == 'songs') & params['best']]['feature'].mode()[0]
    rows = as_percent(comparison[comparison['run'] == 'songs'].set_index('model'))

    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    y = np.array([2, 1, 0]) * 0.8
    for yi, (key, label, detail, color) in zip(y, MODELS, strict=True):
        r = rows.loc[key]
        stem(ax, r['average'], yi, r['ci_lower'], r['ci_upper'], color)
        ax.annotate(
            f'{r["average"]:.1f}%',
            (r['ci_upper'], yi),
            xytext=(9, 0),
            textcoords='offset points',
            va='center',
            fontsize=12,
            color=color if color != NEUTRAL else INK,
        )
        ax.text(
            -0.02,
            yi + 0.06,
            label.format(best=best),
            transform=ax.get_yaxis_transform(),
            ha='right',
            va='bottom',
            fontsize=11.5,
            color=INK,
        )
        ax.text(
            -0.02, yi - 0.04, detail, transform=ax.get_yaxis_transform(), ha='right', va='top', fontsize=9, color=SOFT
        )
    ax.axvline(50, color=NEUTRAL, ls=(0, (3, 3)), lw=1)
    ax.set_yticks([])
    ax.set_xlim(49.8, 54.6)
    ax.set_ylim(-0.45, y.max() + 0.5)
    ax.set_xticks(range(50, 55), [f'{t}%' for t in range(50, 55)])
    clean(ax)
    ax.set_title('Model comparison', pad=10, x=-0.3)
    return fig


def fig_features(single: pd.DataFrame) -> plt.Figure:
    """Plots the performance of each feature and the "rules" they assert, (e.g., louder -> more popular)."""
    rows = as_percent(single[single['subset'] == 'songs'].set_index('feature'))
    rows = rows.loc[(rows['average'] - 50).abs().sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(rows))[::-1] * 0.55
    for yi, (feat, r) in zip(y, rows.iterrows(), strict=True):
        a, lo, hi = r['average'], r['ci_lower'], r['ci_upper']
        color = NEUTRAL if feat == 'year' else direction(lo, hi)
        stem(ax, a, yi, lo, hi, color, ms=10)

        # Formatting feature names on the chart
        right = a >= 50
        name_x = min(50, lo) - 0.1 if right else max(50, hi) + 0.1
        label = 'release year' if feat == 'year' else feat
        ax.text(name_x, yi, label, ha='right' if right else 'left', va='center', fontsize=10.5, color=INK)
        ax.text(
            hi + 0.08 if right else lo - 0.08,
            yi,
            f'{a:.1f}',
            ha='left' if right else 'right',
            va='center',
            fontsize=9.5,
            color=SOFT,
        )
    ax.axvline(50, color=NEUTRAL, lw=1)
    ax.text(46.75, y.max() + 0.55, '< less of it wins', color=LESS, fontsize=10)
    ax.text(53.35, y.max() + 0.55, 'more of it wins >', color=MORE, fontsize=10, ha='right')
    ax.set_yticks([])
    ax.set_xlim(46.6, 53.4)
    ax.set_ylim(-0.4, y.max() + 0.85)
    ax.set_xticks(range(47, 54), [f'{t}%' for t in range(47, 54)])
    clean(ax)
    ax.set_title('Single features', pad=10)
    return fig


def feature_order(single: pd.DataFrame) -> list[str]:
    """Sort audio features by (abs(acc) - 50%) on the songs sample, for consistency across figures."""
    songs = single[(single['subset'] == 'songs') & single['feature'].isin(AUDIO)].set_index('feature')
    return (songs['average'] - 0.5).abs().sort_values(ascending=False).index.tolist()


def fig_genres(by_genre: pd.DataFrame, order: list[str]) -> plt.Figure:
    """Create a small multiples chart with one lollipop chart per feature and one row per genre."""
    genres = sorted(by_genre['genre'].unique())
    y = np.arange(len(genres))[::-1]
    fig, axes = plt.subplots(2, 5, figsize=(15, 8.5), sharex=True, sharey=True)
    for ax, feat in zip(axes.flat, order, strict=True):
        rows = as_percent(by_genre[by_genre['feature'] == feat].set_index('genre').loc[genres])
        for i, yi in enumerate(y):
            if i % 2 == 0:
                ax.axhspan(yi - 0.5, yi + 0.5, color='#F5F5F5', zorder=0)
        for yi, (_, r) in zip(y, rows.iterrows(), strict=True):
            color = direction(r['ci_lower'], r['ci_upper'])
            stem(ax, r['average'], yi, r['ci_lower'], r['ci_upper'], color, lw=4, ms=6)
        ax.axvline(50, color=NEUTRAL, lw=0.8)
        ax.set_title(feat, fontsize=12, loc='center')
        ax.set_ylim(-0.6, len(genres) - 0.4)
        clean(ax)
    for ax in axes[:, 0]:
        ax.set_yticks(y, genres)
    for ax in axes[1]:
        ax.set_xticks([45, 50, 55], ['45%', '50%', '55%'])
    fig.suptitle('Single features by genre', x=0.01, ha='left', fontsize=15, fontweight='demibold')
    fig.tight_layout()
    return fig


def fig_artist(catalog: pd.DataFrame, name: str) -> plt.Figure:
    """Scatter plot of one artist's catalog, plotting loudness against popularity with one pair drawn and a tally of every pair.

    The pair is built from the most popular song and the song at the middle of the popularity ranking.
    """
    ranked = catalog.sort_values(['popularity', 'title'], ascending=[False, True]).reset_index(drop=True)
    top, mid = ranked.iloc[0], ranked.iloc[len(ranked) // 2]
    pair_color = MORE if top['loudness'] > mid['loudness'] else LESS
    correct, scored, _ = score_pairs(catalog['loudness'], catalog['popularity'])
    share = correct / scored

    fig, (ax, bar) = plt.subplots(2, 1, figsize=(8.5, 6.2), gridspec_kw={'height_ratios': [5, 0.45]})

    # Songs at popularity 0 are hollow
    zero = catalog['popularity'] == 0
    heard, unheard = catalog[~zero], catalog[zero]
    ax.scatter(heard['loudness'], heard['popularity'], s=26, color=NEUTRAL, alpha=0.55, lw=0)
    ax.scatter(unheard['loudness'], unheard['popularity'], s=26, facecolor='none', edgecolor=NEUTRAL, lw=0.9)

    ax.plot([top['loudness'], mid['loudness']], [top['popularity'], mid['popularity']], color=pair_color, lw=2)
    for song, dx, ha in [(top, 9, 'left'), (mid, -9, 'right')]:
        point = (song['loudness'], song['popularity'])
        ax.plot(*point, 'o', color=pair_color, ms=10, mec='white', mew=1.5, zorder=3)
        ax.annotate(
            song['title'],
            point,
            xytext=(dx, 4),
            textcoords='offset points',
            fontsize=10,
            color=INK,
            ha=ha,
            path_effects=HALO,
            zorder=4,
        )

    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['bottom', 'left']:
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=SOFT)
    ax.set_xlabel('loudness (dB)', color=SOFT)
    ax.text(0, -0.13, 'quieter', transform=ax.transAxes, fontsize=9, color=SOFT)
    ax.text(1, -0.13, 'louder', transform=ax.transAxes, fontsize=9, color=SOFT, ha='right')
    ax.set_ylabel('popularity', color=SOFT)
    ax.set_ylim(-6, 106)
    ax.set_title(f"{name}'s catalog", pad=10)

    # Every scored pair, split by which song won, against a coin flip
    bar.barh(0, share, color=MORE, alpha=0.85)
    bar.barh(0, 1 - share, left=share, color=LESS, alpha=0.85)
    bar.axvline(0.5, color='white', lw=1.5, ls=(0, (2, 2)))
    bar.text(0.01, 0, f'louder won {share:.1%}', va='center', color='white', fontsize=10)
    bar.text(0.99, 0, f'quieter won {1 - share:.1%}', va='center', ha='right', color='white', fontsize=10)
    bar.set_xlim(0, 1)
    bar.axis('off')
    bar.set_title(
        f'all {scored:,} scored pairs (dotted line = random guessing)', fontsize=9, color=SOFT, fontweight='normal', pad=3
    )
    fig.tight_layout()
    return fig


def main() -> None:
    comparison = pd.read_csv(RESULTS / 'model_comparison.csv')
    params = pd.read_csv(RESULTS / 'model_params.csv')
    single = pd.read_csv(RESULTS / 'single_feature.csv')
    by_genre = pd.read_csv(RESULTS / 'by_genre.csv')

    # songs sample for the example artist: no spoken, short, or live-duplicate tracks
    cols = ['uuid', 'title', 'popularity', 'loudness', 'liveness', 'is_multi', 'is_short', 'is_spoken']
    df = pd.read_parquet(DATASET, columns=cols)
    solo_rows = df[~df['is_multi']]
    not_songs = solo_rows['is_spoken'].astype(bool) | solo_rows['is_short'].astype(bool) | live_dupes(solo_rows)
    songs = solos(solo_rows[~not_songs])

    # The example artist's catalog and own loudness accuracy for the caption
    names = pd.read_parquet(IDS).merge(pd.read_parquet(ARTISTS), on='id').set_index('name')['uuid']
    catalog = songs[songs['uuid'].astype(str) == names[ARTIST]]
    correct, scored, _ = score_pairs(catalog['loudness'], catalog['popularity'])
    average = single[(single['subset'] == 'songs') & (single['feature'] == 'loudness')]['average'].iloc[0]
    n = len(catalog)

    style()
    FIGURES.mkdir(exist_ok=True)
    figures = {
        'models': fig_models(comparison, params),
        'features': fig_features(single),
        'genres': fig_genres(by_genre, feature_order(single)),
        'artist': fig_artist(catalog, ARTIST),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f'{name}.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
    print(
        f'Saved {len(figures)} figures. {ARTIST}: {n} songs, {n * (n - 1) // 2:,} pairs, {scored:,} scored, '
        f'louder wins {correct / scored:.1%} (songs average {average:.1%}).'
    )


if __name__ == '__main__':
    main()
