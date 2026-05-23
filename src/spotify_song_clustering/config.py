from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "rolling_stones_spotify.csv"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DATA_DIR = PROJECT_ROOT / "outputs" / "data"
OUTPUT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
OUTPUT_MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

ID_COLUMNS = ["name", "album", "release_date", "track_number", "id", "uri"]
AUDIO_FEATURE_COLUMNS = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
    "popularity",
    "duration_ms",
]
CLUSTER_FEATURE_COLUMNS = AUDIO_FEATURE_COLUMNS
POPULARITY_THRESHOLD = 70
RANDOM_STATE = 42
N_CLUSTERS = 4
