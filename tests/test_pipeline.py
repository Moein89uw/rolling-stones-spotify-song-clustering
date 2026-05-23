from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotify_song_clustering.data import load_raw_data, clean_data
from spotify_song_clustering.analysis import album_recommendations
from spotify_song_clustering.clustering import scale_features, evaluate_cluster_counts
from spotify_song_clustering.config import DATA_RAW, CLUSTER_FEATURE_COLUMNS


def test_clean_data_removes_exported_index_column():
    raw = load_raw_data(DATA_RAW)
    clean = clean_data(raw)
    assert "Unnamed: 0" not in clean.columns
    assert clean.shape[0] == raw.shape[0]
    assert clean[CLUSTER_FEATURE_COLUMNS].isna().sum().sum() == 0


def test_album_recommendations_return_ranked_albums():
    clean = clean_data(load_raw_data(DATA_RAW))
    stats = album_recommendations(clean)
    assert not stats.empty
    assert {"album", "popular_track_count", "average_popularity"}.issubset(stats.columns)
    assert stats.iloc[0]["popular_track_count"] >= stats.iloc[1]["popular_track_count"]


def test_cluster_metrics_created_for_expected_k_values():
    clean = clean_data(load_raw_data(DATA_RAW))
    X_scaled, _ = scale_features(clean, CLUSTER_FEATURE_COLUMNS)
    metrics = evaluate_cluster_counts(X_scaled, 2, 4)
    assert list(metrics["k"]) == [2, 3, 4]
    assert metrics["silhouette_score"].notna().all()
