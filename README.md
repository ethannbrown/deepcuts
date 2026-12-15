# deepcuts
[![CI](https://github.com/ethannbrown/deepcuts/actions/workflows/ci.yaml/badge.svg)](https://github.com/ethannbrown/deepcuts/actions/workflows/ci.yaml)

**Can audio features predict which of an artist's songs will become hits?**

In music, predicting how successful a song will be is largely a measure of how famous the artist is. Artists like Drake or Taylor Swift are almost **guaranteed** to chart whenever they drop. The goal of this project is a more focused analysis. Within an artist's own catalog, can audio predict which of their songs became a hit? Here a "hit" is defined relative to the performance of an individual artist. By only analyzing songs within discographies, the artist's fame, label, genre, and fanbase are held fixed.

## Status

WIP

## Approach

- **Pairwise comparison:** given a pair of songs from an artist, which one is more popular?
- **Model scoring:** how often does the audio feature model make a correct prediction?
- **Equal-weighted average:** each artist gets one score, and the final metric is the average across all artists.
- **Leakage prevention:** models are always scored on artists they haven't seen.
- **Baseline:** a model predicting on fixed audio feature rules (e.g., louder song = popular).

## Data

20,680 artists were collected from *Every Noise at Once* based on a list of 205 affiliated subgenres. 19,610 artists met a threshold of >= 100 monthly listeners.
19,206 artists remained after cleaning. Their entire discographies were collected via *ReccoBeats API* for a final dataset of 2,635,971 tracks and audio features.
Popularity is based on Spotify's 0–100 score, collected once in November 2026. The table below summarizes the collection process, broken down by genre:

| **Genre** | **\# of artists** | **Median catalog size** | **\# of tracks** |
| :--- | :---: | :---: | :---: |
| Electronic | 2,244 | 81 | 269,190 |
| Latin | 2,143 | 107 | 366,410 |
| Hip-Hop | 2,020 | 95.5 | 292,756 |
| Pop | 1,554 | 57 | 151,291 |
| Rock | 1,211 | 128 | 245,126 |
| Jazz | 1,100 | 114 | 260,405 |
| Folk | 1,061 | 92 | 163,378 |
| Caribbean | 894 | 75.5 | 120,597 |
| Metal | 858 | 81 | 92,891 |
| Blues | 811 | 100 | 134,668 |
| Indie | 797 | 64 | 67,928 |
| African | 680 | 48 | 45,667 |
| Country | 679 | 103 | 113,166 |
| Punk | 623 | 70 | 68,995 |
| Ambient | 593 | 65 | 71,291 |
| R&B | 562 | 56.5 | 41,595 |
| Soul | 519 | 73 | 59,295 |
| Funk | 473 | 59 | 46,437 |
| Gospel | 384 | 39 | 24,885 |

## Pipeline

| Stage | Steps | Scripts | Output |
|---|---|---|---|
| Artists | Artist collection, monthly listener collection and threshold, genre assignment, ReccoBeats UUIDs | src/collect/artists.py, listeners.py, resolve.py, src/prepare/merge.py, src/collect/ids.py | artists.parquet, ids.parquet |
| Albums | Album collection, compilations, and duplicate editions dropped | src/collect/albums.py, src/prepare/clean_albums.py | albums_clean.parquet |
| Tracks | Track collection, duplicates, mixes, near-copies, and reissues dropped | src/collect/tracks.py, src/prepare/clean_tracks.py | tracks_clean.parquet |
| Dataset | Audio features, join, feature checks, flags | src/collect/features.py, src/prepare/build.py | dataset.parquet |

src/collect/ scripts collect from Every Noise at Once, Spotify, and ReccoBeats. ~50 hours of collecting, they can't be run reproducibly because the data is a point-in-time snapshot.
src/prepare/ scripts rebuild from the collected files in minutes. All file paths defined in config.py, data isn't committed.

## Reproducing the data

Raw collection outputs (albums.parquet, tracks.parquet) weren't kept. clean_albums.py and clean_tracks.py document how albums_clean.parquet and tracks_clean.parquet were built, but can't be rerun.
With the remaining files in data/inputs/, from the project root:

```
uv sync
uv run python -m src.prepare.merge
uv run python -m src.prepare.build
```

Saving and checking outputs against a reference copy:

```
uv run python -m reference save
uv run python -m reference check
```

For tests: `uv sync --extra collection`, then `uv run pytest`. For linting: `uv run ruff check .`

## Next steps

- **Within-album analysis:** songs from the same album share a release year and a promotion cycle. With tweaks to the collection process (artist-centric to album-centric), this version of the project could remove those two confounders.
- **Genre-specific analysis:** song pairs stay within an artist, but the model learns a separate rule for each genre. Signals of popularity may differ between genres; this version of the project would test that.
