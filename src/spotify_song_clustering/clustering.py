from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import CLUSTER_FEATURE_COLUMNS, N_CLUSTERS, RANDOM_STATE


def scale_features(df: pd.DataFrame, feature_cols: list[str] = CLUSTER_FEATURE_COLUMNS):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])
    return X_scaled, scaler


def run_pca(X_scaled, n_components: int = 2):
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    pca_summary = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(n_components)],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
    })
    return X_pca, pca, pca_summary


def evaluate_cluster_counts(X_scaled, min_k: int = 2, max_k: int = 8) -> pd.DataFrame:
    rows = []
    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(X_scaled)
        rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette_score": float(silhouette_score(X_scaled, labels)),
        })
    return pd.DataFrame(rows)


def fit_kmeans(X_scaled, n_clusters: int = N_CLUSTERS):
    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20)
    labels = model.fit_predict(X_scaled)
    return model, labels


def cluster_profile(df: pd.DataFrame, feature_cols: list[str] = CLUSTER_FEATURE_COLUMNS) -> pd.DataFrame:
    profile = df.groupby("cluster")[feature_cols].mean().round(3).reset_index()
    counts = df.groupby("cluster").size().rename("track_count").reset_index()
    return counts.merge(profile, on="cluster")


def add_cluster_labels(df: pd.DataFrame, labels, X_pca) -> pd.DataFrame:
    out = df.copy()
    out["cluster"] = labels
    out["pc1"] = X_pca[:, 0]
    out["pc2"] = X_pca[:, 1]
    return out


def save_models(output_dir: Path, scaler, pca, kmeans) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, output_dir / "scaler.joblib")
    joblib.dump(pca, output_dir / "pca.joblib")
    joblib.dump(kmeans, output_dir / "kmeans_song_cluster_model.joblib")
