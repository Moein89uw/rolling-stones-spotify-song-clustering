from __future__ import annotations

from pathlib import Path
from typing import Iterable
import pandas as pd

from .config import AUDIO_FEATURE_COLUMNS


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the Spotify dataset."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Rolling Stones Spotify track dataset.

    The raw file is already mostly clean. This function removes exported index
    columns, trims string fields, converts release dates, coerces numeric audio
    features, removes exact duplicates, and drops rows with missing critical
    feature values.
    """
    cleaned = df.copy()
    unnamed_cols = [col for col in cleaned.columns if str(col).lower().startswith("unnamed")]
    cleaned = cleaned.drop(columns=unnamed_cols, errors="ignore")

    string_cols = ["name", "album", "id", "uri"]
    for col in string_cols:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    if "release_date" in cleaned.columns:
        cleaned["release_date"] = pd.to_datetime(cleaned["release_date"], errors="coerce")
        cleaned["release_year"] = cleaned["release_date"].dt.year

    for col in AUDIO_FEATURE_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "duration_ms" in cleaned.columns:
        cleaned["duration_min"] = cleaned["duration_ms"] / 60000

    cleaned = cleaned.drop_duplicates()
    required_cols = [col for col in AUDIO_FEATURE_COLUMNS if col in cleaned.columns]
    cleaned = cleaned.dropna(subset=required_cols)

    # Keep a stable column order when possible.
    preferred_order = [
        "name", "album", "release_date", "release_year", "track_number", "id", "uri",
        "acousticness", "danceability", "energy", "instrumentalness", "liveness",
        "loudness", "speechiness", "tempo", "valence", "popularity",
        "duration_ms", "duration_min"
    ]
    ordered = [col for col in preferred_order if col in cleaned.columns]
    remaining = [col for col in cleaned.columns if col not in ordered]
    return cleaned[ordered + remaining].reset_index(drop=True)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
