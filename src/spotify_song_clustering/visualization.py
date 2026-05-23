from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from .config import AUDIO_FEATURE_COLUMNS


def _save(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def popularity_distribution(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(df["popularity"], bins=20)
    plt.title("Distribution of Track Popularity")
    plt.xlabel("Spotify popularity score")
    plt.ylabel("Track count")
    _save(output_path)


def top_albums(album_stats: pd.DataFrame, output_path: Path, top_n: int = 10) -> None:
    data = album_stats.head(top_n).sort_values("popular_track_count")
    plt.figure(figsize=(9, 6))
    plt.barh(data["album"], data["popular_track_count"])
    plt.title("Top Albums by Number of Popular Tracks")
    plt.xlabel("Tracks with popularity score >= 70")
    plt.ylabel("Album")
    _save(output_path)


def correlation_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    corr = df[AUDIO_FEATURE_COLUMNS].corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True, linewidths=0.2)
    plt.title("Correlation Matrix of Audio Features")
    _save(output_path)


def popularity_by_year(year_stats: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(9, 5))
    plt.plot(year_stats["release_year"], year_stats["average_popularity"], marker="o")
    plt.title("Average Popularity by Release Year")
    plt.xlabel("Release year")
    plt.ylabel("Average popularity")
    _save(output_path)


def scatter_feature_popularity(df: pd.DataFrame, feature: str, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.scatter(df[feature], df["popularity"], alpha=0.55)
    plt.title(f"{feature.title()} vs Popularity")
    plt.xlabel(feature)
    plt.ylabel("Popularity")
    _save(output_path)


def pca_song_map(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(df["pc1"], df["pc2"], alpha=0.55)
    plt.title("Songs Projected into Two PCA Components")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    _save(output_path)


def elbow_curve(metrics: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(metrics["k"], metrics["inertia"], marker="o")
    plt.title("K-Means Elbow Curve")
    plt.xlabel("Number of clusters")
    plt.ylabel("Inertia")
    _save(output_path)


def silhouette_scores(metrics: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(metrics["k"], metrics["silhouette_score"], marker="o")
    plt.title("Silhouette Scores by Number of Clusters")
    plt.xlabel("Number of clusters")
    plt.ylabel("Silhouette score")
    _save(output_path)


def clusters_pca(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="pc1", y="pc2", hue="cluster", palette="tab10", alpha=0.7)
    plt.title("K-Means Song Clusters in PCA Space")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend(title="Cluster")
    _save(output_path)


def cluster_feature_heatmap(profile: pd.DataFrame, output_path: Path) -> None:
    heatmap_data = profile.drop(columns=["track_count"], errors="ignore").set_index("cluster")
    # Row-wise comparison is hard when units differ, so standardize columns for display.
    standardized = (heatmap_data - heatmap_data.mean()) / heatmap_data.std(ddof=0)
    plt.figure(figsize=(11, 5))
    sns.heatmap(standardized, cmap="coolwarm", center=0, linewidths=0.2)
    plt.title("Cluster Profiles, Standardized Feature Means")
    plt.xlabel("Feature")
    plt.ylabel("Cluster")
    _save(output_path)
