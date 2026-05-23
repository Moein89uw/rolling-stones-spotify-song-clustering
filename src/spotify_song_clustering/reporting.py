from __future__ import annotations

from pathlib import Path
import pandas as pd

from .config import N_CLUSTERS, POPULARITY_THRESHOLD


def make_report(
    output_path: Path,
    quality_report: pd.DataFrame,
    album_stats: pd.DataFrame,
    correlations: pd.DataFrame,
    pca_summary: pd.DataFrame,
    cluster_metrics: pd.DataFrame,
    cluster_profile: pd.DataFrame,
) -> None:
    top_albums = album_stats.head(2)[["album", "average_popularity", "popular_track_count", "max_popularity"]]
    corr_pos = correlations[correlations["feature"] != "popularity"].head(4)
    corr_neg = correlations.tail(3)
    best_silhouette = cluster_metrics.sort_values("silhouette_score", ascending=False).iloc[0]

    report = f"""# Rolling Stones Spotify Song Clustering Report

## Data quality

The raw dataset contains {int(quality_report.loc[quality_report['check'] == 'raw_rows', 'value'].iloc[0])} tracks. The cleaned dataset retains {int(quality_report.loc[quality_report['check'] == 'clean_rows', 'value'].iloc[0])} tracks after removing the exported index column, trimming text fields, converting release dates, and validating numeric audio features. No rows were removed for missing audio features.

## Album recommendation logic

Popular songs were defined as tracks with Spotify popularity score of at least {POPULARITY_THRESHOLD}. Albums were ranked first by the number of popular tracks and then by average popularity. The two strongest recommendations are:

{top_albums.to_markdown(index=False)}

## Popularity relationships

The strongest positive correlations with popularity are:

{corr_pos.to_markdown(index=False)}

The strongest negative correlations are:

{corr_neg.to_markdown(index=False)}

These relationships are weak to moderate, so they should be interpreted as exploratory patterns rather than causal effects.

## Dimensionality reduction

Principal component analysis was used to project the standardized audio features into two dimensions for visualization. The first two components explain approximately {pca_summary['explained_variance_ratio'].sum():.1%} of the total variance. This is useful for plotting and interpreting broad song groups, but it does not retain all variation in the original feature space.

## Cluster selection

K-Means was evaluated from 2 to 8 clusters using inertia and silhouette score. The highest silhouette score occurs at k={int(best_silhouette['k'])}, but this project uses k={N_CLUSTERS} for the final segmentation because it creates more interpretable cohorts for recommendation use while still following the elbow curve. This is a business-interpretability choice rather than a claim that the songs are naturally separated into exactly four groups.

Cluster metrics:

{cluster_metrics.to_markdown(index=False)}

## Cluster profiles

{cluster_profile.to_markdown(index=False)}

## Practical interpretation

The clusters can be used as song cohorts for recommendation or playlist design. For example, users who engage with high-energy and loud tracks can be recommended songs from the same high-energy cohort, while users who prefer acoustic or lower-intensity tracks can be routed toward the more acoustic cohort.

## Recommended next steps

1. Validate clusters using listener behavior, such as skips, saves, playlist additions, or repeat listens.
2. Avoid relying only on popularity because it is affected by release timing, catalog availability, marketing, and listener exposure.
3. Test additional clustering methods such as Gaussian Mixture Models or hierarchical clustering.
4. Add artist-level, album-era, lyric, and user-interaction features if available.
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
