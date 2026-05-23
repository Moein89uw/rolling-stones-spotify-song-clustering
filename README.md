# Rolling Stones Spotify Song Clustering

This project analyzes Spotify audio-feature data for Rolling Stones tracks and creates song cohorts using exploratory data analysis, dimensionality reduction, and K-Means clustering. The goal is to understand which audio features help group similar tracks and how those groups can support recommendation logic.

## Project overview

The workflow covers:

- data inspection and cleaning
- exploratory analysis of popularity, albums, release years, and audio features
- album recommendation based on popular-song counts
- correlation analysis between popularity and audio attributes
- Principal Component Analysis (PCA) for dimensionality reduction
- K-Means cluster evaluation using elbow and silhouette metrics
- final song cohort assignment and cluster profiling

## Repository structure

```text
rolling-stones-spotify-song-clustering/
  data/
    raw/
      rolling_stones_spotify.csv
    processed/
      rolling_stones_spotify_cleaned.csv
      rolling_stones_spotify_clustered.csv
  docs/
    project_brief.md
    original_project_brief.docx
    archive/
      original_notebook.ipynb
  notebooks/
    rolling_stones_song_clustering.ipynb
  outputs/
    data/
    figures/
    models/
    reports/
  scripts/
    run_analysis.py
  src/
    spotify_song_clustering/
  tests/
```

## Data

The dataset contains Spotify API-style information for Rolling Stones songs, including track metadata and audio features such as acousticness, danceability, energy, instrumentalness, liveness, loudness, speechiness, tempo, valence, popularity, and duration.

The raw file includes an exported index column named `Unnamed: 0`. The pipeline removes this column before analysis.

## Main findings from the included run

Using a popularity threshold of 70, the two recommended albums are:

1. **Some Girls**
2. **Tattoo You (2009 Re-Mastered)**

The strongest positive correlations with popularity are loudness, danceability, and acousticness. The strongest negative correlations are liveness and speechiness. These relationships are exploratory and should not be interpreted as causal.

For clustering, K-Means was tested from 2 to 8 clusters. The highest silhouette score occurs at `k = 2`, but the final repo uses `k = 4` because it gives more interpretable song cohorts for recommendation and playlist-design use.

The first two PCA components explain about 42.8% of the total variance in the standardized audio features.

## How to run

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the full analysis pipeline:

```bash
python scripts/run_analysis.py
```

Run tests:

```bash
pytest
```

## Key outputs

- `data/processed/rolling_stones_spotify_cleaned.csv`
- `data/processed/rolling_stones_spotify_clustered.csv`
- `outputs/data/album_recommendations.csv`
- `outputs/data/cluster_count_metrics.csv`
- `outputs/data/cluster_profiles.csv`
- `outputs/reports/analysis_report.md`
- `outputs/models/kmeans_song_cluster_model.joblib`
- `outputs/figures/clusters_in_pca_space.png`
- `outputs/figures/cluster_feature_profile_heatmap.png`

## Notes

This is an educational data-science project. The clusters are useful for exploratory cohorting, but a production recommendation system would need listener behavior data, such as saves, skips, playlist additions, repeat listening, and user-level preferences.
