from __future__ import annotations

import pandas as pd
from .config import AUDIO_FEATURE_COLUMNS, POPULARITY_THRESHOLD


def dataset_quality_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize basic data quality checks."""
    rows = [
        {"check": "raw_rows", "value": len(raw_df)},
        {"check": "raw_columns", "value": raw_df.shape[1]},
        {"check": "clean_rows", "value": len(clean_df)},
        {"check": "clean_columns", "value": clean_df.shape[1]},
        {"check": "exact_duplicate_rows_raw", "value": int(raw_df.duplicated().sum())},
        {"check": "missing_values_raw", "value": int(raw_df.isna().sum().sum())},
        {"check": "unique_spotify_ids_clean", "value": int(clean_df["id"].nunique()) if "id" in clean_df else None},
    ]
    return pd.DataFrame(rows)


def album_recommendations(df: pd.DataFrame, threshold: int = POPULARITY_THRESHOLD) -> pd.DataFrame:
    """Rank albums by count of popular songs and average popularity."""
    stats = (
        df.groupby("album")
        .agg(
            track_count=("id", "count"),
            average_popularity=("popularity", "mean"),
            median_popularity=("popularity", "median"),
            popular_track_count=("popularity", lambda s: int((s >= threshold).sum())),
            max_popularity=("popularity", "max"),
        )
        .reset_index()
    )
    stats["average_popularity"] = stats["average_popularity"].round(2)
    stats = stats.sort_values(
        ["popular_track_count", "average_popularity", "max_popularity", "track_count"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    stats["recommended_top_two"] = stats.index < 2
    return stats


def popularity_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate correlations between numeric track attributes and popularity."""
    corr = df[AUDIO_FEATURE_COLUMNS].corr(numeric_only=True)["popularity"].sort_values(ascending=False)
    return corr.rename("correlation_with_popularity").reset_index().rename(columns={"index": "feature"})


def popularity_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize average popularity by release year."""
    return (
        df.groupby("release_year")
        .agg(track_count=("id", "count"), average_popularity=("popularity", "mean"))
        .reset_index()
        .sort_values("release_year")
    )


def audio_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for audio and popularity variables."""
    return df[AUDIO_FEATURE_COLUMNS].describe().T.reset_index().rename(columns={"index": "feature"})
