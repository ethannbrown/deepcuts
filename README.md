# deepcuts
[![CI](https://github.com/ethannbrown/deepcuts/actions/workflows/ci.yaml/badge.svg)](https://github.com/ethannbrown/deepcuts/actions/workflows/ci.yaml)

**Can audio features predict which of an artist's songs will become hits?**

In music, predicting how successful a song will be is largely a measure of how famous the artist is. Artists like Drake or Taylor Swift are almost **guaranteed** to chart whenever they drop. The goal of this project is a more focused analysis. Within an artist's own catalog, can audio predict which of their songs became a hit? Here a "hit" is defined relative to the performance of an individual artist. By only analyzing songs within discographies, artist fame, label, genre, and fanbase are held fixed.

## Status

v2.0 complete (December 2026). Currently working on v2.1: within-album analysis.

**Result:** within an artist's catalog, audio picks the more popular song **53.8%** of the time (95% CI 53.6–54.0%), compared to 50% for random guessing. The signal is small, but it holds across 18,185 artists and every robustness check.

## Approach

- **Pairwise comparison:** given a pair of songs from an artist, which one is more popular?
- **Model scoring:** how often does an audio feature model make a correct prediction?
- **Equal-weighted average:** each artist gets one score, and the final metric is the average across all artists.
- **Baseline:** a model predicting on fixed audio feature rules (e.g., louder song = popular).
- **Leakage prevention:** models are always scored on artists they haven't seen.
- **Robustness checks:** testing whether release year, filler tracks, or duplicates explain the signal.

## Data

20,680 artists were collected from *Every Noise at Once* based on a list of 205 affiliated subgenres. 19,610 artists met a threshold of >= 100 monthly listeners.
19,206 artists remained after cleaning. Their entire discographies were collected via *ReccoBeats API* for a final dataset of 2,635,971 tracks and audio features.
Popularity is based on Spotify's 0–100 score, collected once in November 2026. The table below summarizes the collection process:

<details>
<summary>Breakdown by genre</summary>

| **Genre** | **\# of artists** | **\# of tracks** | **Genre** | **\# of artists** | **\# of tracks** |
| :--- | :---: | :---: | :--- | :---: | :---: |
| electronic | 2,244 | 269,190 | indie | 797 | 67,928 |
| latin | 2,143 | 366,410 | african | 680 | 45,667 |
| hip-hop | 2,020 | 292,756 | country | 679 | 113,166 |
| pop | 1,554 | 151,291 | punk | 623 | 68,995 |
| rock | 1,211 | 245,126 | ambient | 593 | 71,291 |
| jazz | 1,100 | 260,405 | r-n-b | 562 | 41,595 |
| folk | 1,061 | 163,378 | soul | 519 | 59,295 |
| caribbean | 894 | 120,597 | funk | 473 | 46,437 |
| metal | 858 | 92,891 | gospel | 384 | 24,885 |
| blues | 811 | 134,668 |  |  |  |

</details>

## Results

Within an artist's catalog, audio picks the more popular song **53.8%** of the time (95% CI 53.6–54.0%), against 50% for a coin flip. The signal is real but small. It holds across 18,185 artists and 157.9 million song pairs, every one scored on an artist the model never trained on.

Three models are compared, from simplest to most complex:

- **Loudness alone:** the best single feature as a fixed rule, predicting the louder song every time: 52.5% (52.3–52.7%).
- **Unit-weighted model:** all 10 features are assigned their respective direction and given equal weight: 53.0% (52.8–53.2%).
- **Logistic model:** all 10 features with learned weights: 53.8% (53.6–54.0%), 1.3 points (1.1–1.5) above loudness alone.

![Model comparison](figures/models.png)

*Each dot is the average across artists, the thin line is its 95% CI, and the dashed line represents a random baseline.*

Results use the `songs` sample: solo tracks without spoken, short (skits, interludes), or live-duplicate tracks, for 1,721,801 tracks from 18,555 artists. Including every solo track raises the logistic model to 54.9% (54.7–55.1%), most likely because those tracks are easy to distinguish from hits. The headline result uses the stricter sample.

### Single features

Loudness, valence, danceability, and energy exhibit a positive correlation with hits. Speechiness, instrumentalness, liveness, and acousticness lean the opposite direction. Tempo and mode are indistinguishable from chance. The strongest, loudness, is 2.5 points above 50%.

![Single features](figures/features.png)

*For every pair of songs by the same artist, we check whether the more popular song had more or less of each feature. Loudness at 52.5% means the more popular song was the louder one in 52.5% of pairs. Gray features have a confidence interval which includes 50%. Release year is gray because it isn't audio and is shown for reference.*

### By genre

Most features keep their direction across the 19 genres. Loudness favors the louder song in 15 of them, most in electronic (55.9%) and pop (54.8%). Ambient is the clear exception, where the quieter song wins 56.1% of the time.

![Single features by genre](figures/genres.png)

### One artist

Drake has 211 songs in the sample, so 22,155 possible pairs. 694 are ties in popularity and 4 are feature ties, leaving 21,457 scorable pairs. The louder song wins 51.9% of them, a little under the 52.5% average across all artists.

![Drake's catalog](figures/artist.png)

*Each dot is a song and hollow dots are songs with popularity = 0. The bar splits every scored pair by which song won, quieter (blue) or louder (red), and the dotted line represents a random baseline.*

## Robustness checks

Experimenting with the data and models to remove confounders and verify the predictive signal of the audio features.

| Check | Question | Result |
|---|---|---|
| Randomized popularity | Could the method find a pattern when the target is shuffled? | **No**. Features lose their signal, which shows it doesn't come from the method itself. |
| Year-grouped comparisons | Is the model predicting year rather than popularity? | **No**. Accuracy holds at 53.7% (53.5–53.9%). |
| Year as a feature | Can you predict popularity through release year alone? | **Barely**. Release year alone scores 49.2% (48.9–49.6%), meaning older songs win slightly more. |
| Non-standard tracks | Are remixes, live versions, skits, and other "filler" tracks skewing the result? | **No**. Small change in accuracy at 53.4% (53.3–53.6%) after removal. |
| Duplicate tracks | Is the model scoring copies of the same track? | **No**. Duplicates represent <0.2% of all scored pairs. |
| Training sample size | Do the results break if we change the cap on training samples? | **No**. Performance stays consistent across 50, 100, and 200 pairs per artist. |

For year-grouped pairs, the logistic model's advantage over loudness alone shrinks to 0.5 points (0.3–0.7), so part of the audio features' signal is connected to release year.

## Limitations

- **Point-in-time snapshot:** popularity is a dynamic variable, while the dataset reflects one state from Nov 2026.
- **Release years:** cross-checking a 2,000-artist sample against *MusicBrainz* revealed that 22.7% of top songs and 14.9% of other songs were dated differently from their original release (likely due to remasters and reissues).
- **Unheard records:** 15.7% of songs are listed on albums where every song is at popularity 0. After setting a popularity floor of 1, loudness still reaches a single-feature accuracy of 52.3% (52.1–52.5%).
- **Compressed feature scope:** songs are represented by 10 Spotify-style audio features from *ReccoBeats*; this leaves out finer music details (e.g., songwriting, lyricism) and external factors (e.g., marketing, playlisting). Singles in particular tend to be mastered louder and promoted harder, so promotion alone could produce part of the loudness signal.
- **Catalog and genre scope:** the artist sample is limited to artists listed in *Every Noise at Once* with each artist mapped to a singular genre.

## Pipeline

| Stage | Steps | Scripts | Output |
|---|---|---|---|
| Artists | Artist collection, monthly listener collection and threshold, genre assignment, ReccoBeats UUIDs | src/collect/artists.py, listeners.py, resolve.py, src/prepare/merge.py, src/collect/ids.py | artists.parquet, ids.parquet |
| Albums | Album collection, compilations, and duplicate editions dropped | src/collect/albums.py, src/prepare/clean_albums.py | albums_clean.parquet |
| Tracks | Track collection, duplicates, mixes, near-copies, and reissues dropped | src/collect/tracks.py, src/prepare/clean_tracks.py | tracks_clean.parquet |
| Dataset | Audio features, join, feature checks, flags | src/collect/features.py, src/prepare/build.py | dataset.parquet |

src/collect/ scripts collect from Every Noise at Once, Spotify, and ReccoBeats. After ~50 hours of collecting, they can't be rerun reproducibly because the data is a point-in-time snapshot.
src/prepare/ scripts rebuild from the collected files in minutes. All file paths are defined in config.py, and data isn't committed.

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

For tests: `uv sync --extra collection`, then `uv run pytest`. For linting: `uv run ruff check .` and `uv run ruff format --check .`<br>CI is set up and runs all three on every push.

## Next steps

- **Collection and storage**: rebuilding the collection pipeline to run in the cloud via AWS (EC2, S3), with every raw output saved.
- **Within-album analysis:** songs from the same album share a release year and a promotion cycle. With a different approach to data modeling and collection (artist-centric to album-centric), this version of the project could remove release year as a confounder and reduce the effect of promotion.
- **Genre-specific analysis:** hierarchical modeling. Song pairs stay within an album, and the model learns how much each genre's rule differs from the overall one.
- **Model complexity**: implementing a gradient boosted ranker to compare with logistic regression, for the purpose of assessing nonlinear relationships, feature interactions, and ranking performance.
