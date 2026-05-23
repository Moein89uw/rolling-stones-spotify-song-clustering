from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotify_song_clustering.config import (
    DATA_RAW, DATA_PROCESSED_DIR, OUTPUT_DATA_DIR, OUTPUT_FIGURES_DIR,
    OUTPUT_REPORTS_DIR, OUTPUT_MODELS_DIR, CLUSTER_FEATURE_COLUMNS, N_CLUSTERS
)
from spotify_song_clustering.data import load_raw_data, clean_data, save_dataframe
from spotify_song_clustering.analysis import (
    dataset_quality_report, album_recommendations, popularity_correlations,
    popularity_by_year, audio_feature_summary
)
from spotify_song_clustering.clustering import (
    scale_features, run_pca, evaluate_cluster_counts, fit_kmeans,
    cluster_profile, add_cluster_labels, save_models
)
from spotify_song_clustering.reporting import make_report
from spotify_song_clustering import visualization as viz


def main() -> None:
    for directory in [DATA_PROCESSED_DIR, OUTPUT_DATA_DIR, OUTPUT_FIGURES_DIR, OUTPUT_REPORTS_DIR, OUTPUT_MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(DATA_RAW)
    clean_df = clean_data(raw_df)

    quality = dataset_quality_report(raw_df, clean_df)
    album_stats = album_recommendations(clean_df)
    correlations = popularity_correlations(clean_df)
    year_stats = popularity_by_year(clean_df)
    summary = audio_feature_summary(clean_df)

    X_scaled, scaler = scale_features(clean_df, CLUSTER_FEATURE_COLUMNS)
    X_pca, pca, pca_summary = run_pca(X_scaled)
    cluster_metrics = evaluate_cluster_counts(X_scaled, 2, 8)
    kmeans, labels = fit_kmeans(X_scaled, N_CLUSTERS)
    clustered_df = add_cluster_labels(clean_df, labels, X_pca)
    profile = cluster_profile(clustered_df, CLUSTER_FEATURE_COLUMNS)

    save_dataframe(clean_df, DATA_PROCESSED_DIR / "rolling_stones_spotify_cleaned.csv")
    save_dataframe(clustered_df, DATA_PROCESSED_DIR / "rolling_stones_spotify_clustered.csv")
    save_dataframe(quality, OUTPUT_DATA_DIR / "data_quality_report.csv")
    save_dataframe(album_stats, OUTPUT_DATA_DIR / "album_recommendations.csv")
    save_dataframe(correlations, OUTPUT_DATA_DIR / "popularity_correlations.csv")
    save_dataframe(year_stats, OUTPUT_DATA_DIR / "popularity_by_year.csv")
    save_dataframe(summary, OUTPUT_DATA_DIR / "audio_feature_summary.csv")
    save_dataframe(pca_summary, OUTPUT_DATA_DIR / "pca_explained_variance.csv")
    save_dataframe(cluster_metrics, OUTPUT_DATA_DIR / "cluster_count_metrics.csv")
    save_dataframe(profile, OUTPUT_DATA_DIR / "cluster_profiles.csv")
    save_models(OUTPUT_MODELS_DIR, scaler, pca, kmeans)

    viz.popularity_distribution(clean_df, OUTPUT_FIGURES_DIR / "popularity_distribution.png")
    viz.top_albums(album_stats, OUTPUT_FIGURES_DIR / "top_albums_by_popular_tracks.png")
    viz.correlation_heatmap(clean_df, OUTPUT_FIGURES_DIR / "audio_feature_correlation_heatmap.png")
    viz.popularity_by_year(year_stats, OUTPUT_FIGURES_DIR / "average_popularity_by_release_year.png")
    viz.scatter_feature_popularity(clean_df, "energy", OUTPUT_FIGURES_DIR / "energy_vs_popularity.png")
    viz.scatter_feature_popularity(clean_df, "danceability", OUTPUT_FIGURES_DIR / "danceability_vs_popularity.png")
    viz.scatter_feature_popularity(clean_df, "valence", OUTPUT_FIGURES_DIR / "valence_vs_popularity.png")
    viz.pca_song_map(clustered_df, OUTPUT_FIGURES_DIR / "pca_song_map.png")
    viz.elbow_curve(cluster_metrics, OUTPUT_FIGURES_DIR / "kmeans_elbow_curve.png")
    viz.silhouette_scores(cluster_metrics, OUTPUT_FIGURES_DIR / "kmeans_silhouette_scores.png")
    viz.clusters_pca(clustered_df, OUTPUT_FIGURES_DIR / "clusters_in_pca_space.png")
    viz.cluster_feature_heatmap(profile, OUTPUT_FIGURES_DIR / "cluster_feature_profile_heatmap.png")

    make_report(
        OUTPUT_REPORTS_DIR / "analysis_report.md",
        quality, album_stats, correlations, pca_summary, cluster_metrics, profile
    )

    print("Analysis complete.")
    print(f"Cleaned rows: {len(clean_df)}")
    print(f"Final clusters: {N_CLUSTERS}")
    print(f"Top album recommendations: {', '.join(album_stats.head(2)['album'].tolist())}")


if __name__ == "__main__":
    main()
