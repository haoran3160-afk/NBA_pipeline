from __future__ import annotations

"""
DS3003 NBA project pipeline.

This file is organized as a modular, reproducible data-science workflow:

1. Path and data-source configuration.
2. Raw-data loading with cached CSV fallbacks.
3. Column standardization and player-level cleaning.
4. Basketball feature engineering.
5. Stage A reference replication on the original 2022-23 dataset.
6. Stage B latest-season redo and extension on the 2025-26 dataset.
7. Regression, position_group classification, KMeans clustering, and ranking.
8. CSV, PNG, and Markdown outputs for the report and presentation.

Interpretation boundaries:
- `elite_player` is an engineered ranking label, not an official NBA award.
- Classification predicts `position_group`, not player quality.
- Best players are ranked by `best_player_score`, not classification probability.
- KMeans explains player style groups and does not decide who is best.
"""

import argparse
import io
import json
import math
import shutil
import subprocess
import textwrap
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from bs4 import BeautifulSoup
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Project paths and data source URLs.
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"
PREDICTION_TABLE_DIR = ROOT / "outputs" / "prediction" / "tables"
PREDICTION_FIG_DIR = ROOT / "outputs" / "prediction" / "figures"
REPORT_CLUSTER_K = 4

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

ZENODO_LATEST_CSV = "https://zenodo.org/records/19476864/files/nba_stats_2025_2026.csv?download=1"
KAGGLE_ORIGINAL_API = "https://www.kaggle.com/api/v1/datasets/download/amirhosseinmirzaie/nba-players-stats2023-season"
NBASTUFFER_LATEST_URL = "https://www.nbastuffer.com/2025-2026-nba-player-stats/"

# Purpose: Store metadata for one NBA season dataset.
# Input: dataset label, season year, output name, and source URL.
# Output: immutable config object used by loading functions.
@dataclass(frozen=True)
class DatasetSpec:
    """Stable metadata for one NBA season data source."""
    label: str
    season_end: int
    output_name: str
    source_url: str

# Purpose: Create folders needed by the workflow.
# Input: project path constants.
# Output: data, processed, table, figure, and report folders.
def ensure_dirs() -> None:
    """Create the project output folders used by the pipeline."""
    for path in [RAW_DIR, PROCESSED_DIR, TABLE_DIR, FIG_DIR, REPORT_DIR, PREDICTION_TABLE_DIR, PREDICTION_FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)

# Purpose: Fetch public web data with retries.
# Input: URL and timeout value.
# Output: successful HTTP response or final request error.
def get_with_retries(url: str, timeout: int = 60) -> requests.Response:
    """Fetch a URL with bounded retries for unstable public data sources."""
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 * attempt)
    assert last_error is not None
    raise last_error


# Purpose: Standardize raw column names.
# Input: one original column name.
# Output: lower-case schema-friendly column name.
def normalize_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace("%", "pct")
        .replace("+/-", "plus_minus")
        .replace("3p", "fg3")
        .replace("2p", "fg2")
        .replace("/", "_")
        .replace("-", "_")
        .replace(" ", "_")
        .replace(".", "")
    )


# Purpose: Scrape Basketball Reference per-game stats.
# Input: NBA season ending year.
# Output: raw player DataFrame with source URL.
def scrape_basketball_reference_per_game(season_end: int) -> pd.DataFrame:
    url = f"https://www.basketball-reference.com/leagues/NBA_{season_end}_per_game.html"
    response = get_with_retries(url, timeout=30)
    soup = BeautifulSoup(response.text, "html.parser")
    table = soup.find("table", id="per_game_stats")
    if table is None:
        raise RuntimeError(f"Could not find per_game_stats table at {url}")

    rows: list[dict[str, str]] = []
    for tr in table.select("tbody tr"):
        if "thead" in tr.get("class", []):
            continue
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        row = {}
        for cell in cells:
            stat = cell.get("data-stat")
            if stat:
                row[stat] = cell.get_text(strip=True)
        if row.get("player"):
            rows.append(row)
    if not rows:
        raise RuntimeError(f"No player rows parsed from {url}")

    df = pd.DataFrame(rows)
    df["source_url"] = url
    return df


# Purpose: Download the Zenodo latest-season fallback file.
# Input: configured Zenodo CSV URL.
# Output: cached CSV and raw latest-season DataFrame.
def download_zenodo_latest() -> pd.DataFrame:
    response = get_with_retries(ZENODO_LATEST_CSV, timeout=30)
    path = RAW_DIR / "latest_2025_26_zenodo.csv"
    path.write_bytes(response.content)
    df = pd.read_csv(path)
    df["source_url"] = ZENODO_LATEST_CSV
    return df


# Purpose: Convert an HTML stats table to tabular data.
# Input: parsed BeautifulSoup table element.
# Output: DataFrame built from headers and cells.
def html_table_to_frame(table) -> pd.DataFrame:
    headers = [th.get_text(strip=True) for th in table.find_all("th")]
    rows = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        if cells and len(cells) == len(headers):
            rows.append(cells)
    if not rows:
        raise RuntimeError("No data rows parsed from HTML table")
    return pd.DataFrame(rows, columns=headers)


# Purpose: Download latest-season NBAstuffer player stats.
# Input: configured NBAstuffer URL.
# Output: raw latest-season DataFrame with source URL.
def download_nbastuffer_latest() -> pd.DataFrame:
    response = get_with_retries(NBASTUFFER_LATEST_URL, timeout=30)
    soup = BeautifulSoup(response.text, "html.parser")
    table = soup.find("table", id="tablepress-148")
    if table is None:
        tables = soup.find_all("table")
        if not tables:
            raise RuntimeError("NBAstuffer page did not contain any tables")
        table = tables[-1]
    df = html_table_to_frame(table)
    df["source_url"] = NBASTUFFER_LATEST_URL
    return df


# Purpose: Download the original 2022-23 Kaggle dataset.
# Input: configured Kaggle API URL.
# Output: raw original-season DataFrame from the ZIP CSV.
def download_kaggle_original() -> pd.DataFrame:
    response = get_with_retries(KAGGLE_ORIGINAL_API, timeout=60)
    content = response.content
    if content[:2] != b"PK" and shutil.which("curl.exe"):
        fallback_zip = RAW_DIR / "original_2022_23_kaggle_curl.zip"
        subprocess.run(
            [
                "curl.exe",
                "-L",
                "--retry",
                "3",
                "-A",
                USER_AGENT,
                "-o",
                str(fallback_zip),
                KAGGLE_ORIGINAL_API,
            ],
            check=True,
        )
        content = fallback_zip.read_bytes()
    if content[:2] != b"PK":
        raise RuntimeError("Kaggle original dataset download returned a challenge page instead of a ZIP file")
    archive_path = RAW_DIR / "original_2022_23_kaggle.zip"
    archive_path.write_bytes(content)
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not names:
            raise RuntimeError("Kaggle NBA 2023 archive did not contain a CSV file")
        with zf.open(names[0]) as handle:
            df = pd.read_csv(handle)
    df["source_url"] = KAGGLE_ORIGINAL_API
    return df


# Purpose: Load cached data or refresh from source.
# Input: DatasetSpec plus fallback and refresh options.
# Output: raw DataFrame saved under data/raw.
def load_or_download_raw(
    spec: DatasetSpec,
    use_zenodo_fallback: bool = False,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load a cached raw CSV or download the configured NBA data source."""
    raw_path = RAW_DIR / f"{spec.output_name}.csv"
    if raw_path.exists() and not refresh:
        df = pd.read_csv(raw_path)
        if "source_url" not in df.columns:
            df["source_url"] = spec.source_url
        return df

    try:
        if spec.label == "original_2022_23":
            df = download_kaggle_original()
        else:
            df = scrape_basketball_reference_per_game(spec.season_end)
    except Exception:
        if not use_zenodo_fallback:
            raise
        try:
            df = download_zenodo_latest()
        except Exception:
            df = download_nbastuffer_latest()
    df.to_csv(raw_path, index=False)
    return df


# Purpose: Align different data sources to one schema.
# Input: raw source DataFrame.
# Output: DataFrame with common project column names.
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map source-specific column names into the project schema."""
    df = df.copy()
    df.columns = [normalize_name(c) for c in df.columns]
    rename = {
        "rk": "rank",
        "pname": "player",
        "player": "player",
        "name": "player",
        "age": "age",
        "pos": "pos",
        "team": "team",
        "tm": "team",
        "g": "games",
        "gp": "games",
        "gs": "games_started",
        "mp": "minutes",
        "min": "minutes",
        "mpg": "minutes",
        "fg": "fgm",
        "fga": "fga",
        "fgpct": "fg_pct",
        "fg3": "fg3m",
        "fg3a": "fg3a",
        "fg3pct": "fg3_pct",
        "fg2": "fg2m",
        "fg2a": "fg2a",
        "fg2pct": "fg2_pct",
        "efgpct": "efg_pct",
        "ft": "ftm",
        "fta": "fta",
        "ftpct": "ft_pct",
        "orb": "oreb",
        "drb": "dreb",
        "trb": "reb",
        "reb": "reb",
        "ast": "ast",
        "stl": "stl",
        "blk": "blk",
        "tov": "tov",
        "pf": "pf",
        "pts": "pts",
        "ppg": "pts",
        "rpg": "reb",
        "apg": "ast",
        "spg": "stl",
        "bpg": "blk",
        "topg": "tov",
    }
    df = df.rename(columns={c: rename.get(c, c) for c in df.columns})
    return df


# Purpose: Convert numeric fields from strings to numbers.
# Input: DataFrame and text columns to exclude.
# Output: DataFrame with numeric model columns.
def coerce_numeric(df: pd.DataFrame, exclude: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    excluded = set(exclude)
    for col in df.columns:
        if col not in excluded:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# Purpose: Remove duplicate traded-player records.
# Input: player table that may include team split rows.
# Output: one row per player, preferring total rows.
def prefer_total_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "player" not in df.columns:
        raise ValueError("Missing player column")
    if "team" not in df.columns:
        df["team"] = "UNK"

    df = df.copy()
    df["_prefer_total"] = (df["team"] == "TOT").astype(int)
    sort_cols = ["player", "_prefer_total"]
    ascending = [True, False]
    if "games" in df.columns:
        sort_cols.append("games")
        ascending.append(False)
    df = df.sort_values(sort_cols, ascending=ascending)
    df = df.drop_duplicates(subset=["player"], keep="first")
    return df.drop(columns=["_prefer_total"]).reset_index(drop=True)


# Purpose: Clean a raw season table for analysis.
# Input: raw player DataFrame and dataset label.
# Output: cleaned DataFrame and quality-summary dictionary.
def clean_dataset(raw: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Clean one season into a valid player-level analysis table."""
    before_rows = len(raw)
    df = standardize_columns(raw)
    if "team" not in df.columns:
        df["team"] = "UNK"
    required = ["player", "age", "pos", "games", "minutes", "pts", "reb", "ast"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}. Available: {list(df.columns)}")

    df = prefer_total_rows(df)
    after_dedup = len(df)
    df = coerce_numeric(df, exclude=["player", "pos", "team", "source_url", "awards"])

    df["player"] = df["player"].fillna("Unknown").astype(str)
    df["pos"] = df["pos"].fillna("Unknown").astype(str)
    df["team"] = df["team"].fillna("UNK").astype(str)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    missing_values = int(df[numeric_cols].isna().sum().sum())
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median(numeric_only=True))

    valid = (
        df["age"].between(18, 45)
        & (df["games"] > 0)
        & (df["minutes"] >= 0)
        & (df["pts"] >= 0)
        & (df["reb"] >= 0)
        & (df["ast"] >= 0)
    )
    df = df.loc[valid].reset_index(drop=True)
    after_valid = len(df)

    quality = {
        "dataset": label,
        "raw_rows": before_rows,
        "rows_after_player_dedup": after_dedup,
        "rows_after_validity_filter": after_valid,
        "numeric_missing_values_filled": missing_values,
        "unique_players": int(df["player"].nunique()),
        "source_url": str(raw["source_url"].iloc[0]) if "source_url" in raw.columns and len(raw) else "",
    }
    return df, quality


# Purpose: Compute safe ratios.
# Input: numerator and denominator series.
# Output: finite ratio series with invalid values set to zero.
def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    result = num / den.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan).fillna(0)


# Purpose: Normalize values for composite scoring.
# Input: numeric series.
# Output: 0-1 scaled numeric series.
def minmax(series: pd.Series) -> pd.Series:
    lo = series.min()
    hi = series.max()
    if pd.isna(lo) or pd.isna(hi) or math.isclose(float(hi - lo), 0.0):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - lo) / (hi - lo)


# Purpose: Map raw positions to broad groups.
# Input: position string such as G, F, C, or mixed labels.
# Output: Guard, Forward, Center, or Unknown.
def position_group(pos: str) -> str:
    # - F-C / C-F -> Center
    # - G-F / F-G -> Forward
    # - G -> Guard
    text = str(pos).upper()
    if "C" in text:
        return "Center"
    if "F" in text:
        return "Forward"
    if "G" in text:
        return "Guard"
    return "Unknown"


# Purpose: Create basketball features and labels.
# Input: cleaned player DataFrame.
# Output: DataFrame with engineered features and ranking score.
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer basketball features, labels, and the composite ranking score."""
    # - playmaking control:assist_turnover_ratio
    # - shooting quality:shooting_efficiency
    # - role/style:three_point_rate/starter_rate
    df = df.copy()
    uses_total_stats = df["pts"].median() > 50
    denom_games = df["games"] if uses_total_stats else pd.Series(1, index=df.index)
    df["ppg"] = safe_div(df["pts"], denom_games)
    df["rpg"] = safe_div(df["reb"], denom_games)
    df["apg"] = safe_div(df["ast"], denom_games)
    df["spg"] = safe_div(df["stl"], denom_games) if "stl" in df.columns else 0
    df["bpg"] = safe_div(df["blk"], denom_games) if "blk" in df.columns else 0
    df["tov_pg"] = safe_div(df["tov"], denom_games) if "tov" in df.columns else 0
    df["pts_per_min"] = safe_div(df["pts"], df["minutes"])
    df["reb_per_min"] = safe_div(df["reb"], df["minutes"])
    df["ast_per_min"] = safe_div(df["ast"], df["minutes"])
    df["assist_turnover_ratio"] = safe_div(df["ast"], df.get("tov", pd.Series(0, index=df.index)) + 1)
    df["shooting_efficiency"] = df.get("efg_pct", df.get("fg_pct", pd.Series(0, index=df.index))).fillna(0)
    if "fg3a" in df.columns and "fga" in df.columns:
        df["three_point_rate"] = safe_div(df["fg3a"], df["fga"] + 1)
    elif "fg3a" in df.columns:
        df["three_point_rate"] = safe_div(df["fg3a"], df["games"])
    else:
        df["three_point_rate"] = 0

    if "games_started" in df.columns:
        df["starter_rate"] = safe_div(df["games_started"], df["games"])
    else:
        df["starter_rate"] = 0
    df["position_group"] = df["pos"].apply(position_group)

    score = (
        0.30 * minmax(df["ppg"])
        + 0.15 * minmax(df["rpg"])
        + 0.15 * minmax(df["apg"])
        + 0.10 * minmax(df["spg"])
        + 0.10 * minmax(df["bpg"])
        + 0.10 * minmax(df["shooting_efficiency"])
        + 0.10 * minmax(df["pts_per_min"])
        - 0.10 * minmax(df["tov_pg"])
    )
    df["best_player_score"] = score
    threshold = df["best_player_score"].quantile(0.75)
    df["elite_player"] = (df["best_player_score"] >= threshold).astype(int)
    return df


# Purpose: Select the modeling sample.
# Input: featured player DataFrame.
# Output: filtered analysis DataFrame or full fallback.
def analysis_frame(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df[(df["games"] >= 10) & (df["minutes"] >= 5)].copy()
    return filtered if len(filtered) >= 100 else df.copy()

# Purpose: Define classifier input columns.
# Input: featured DataFrame.
# Output: feature list excluding labels and ranking fields.
def classification_features(df: pd.DataFrame) -> list[str]:
    base = [
        "age",
        "games",
        "minutes",
        "fg_pct",
        "fg3_pct",
        "efg_pct",
        "ft_pct",
        "ppg",
        "rpg",
        "apg",
        "spg",
        "bpg",
        "tov_pg",
        "pts_per_min",
        "reb_per_min",
        "ast_per_min",
        "assist_turnover_ratio",
        "shooting_efficiency",
        "three_point_rate",
        "starter_rate",
    ]
    return [col for col in base if col in df.columns]


# Purpose: Define regression input columns.
# Input: featured DataFrame.
# Output: feature list for predicting points.
def regression_features(df: pd.DataFrame) -> list[str]:
    base = [
        "age",
        "games",
        "minutes",
        "fg_pct",
        "fg3_pct",
        "efg_pct",
        "ft_pct",
        "rpg",
        "apg",
        "spg",
        "bpg",
        "tov_pg",
        "reb_per_min",
        "ast_per_min",
        "assist_turnover_ratio",
        "shooting_efficiency",
        "three_point_rate",
        "starter_rate",
    ]
    return [col for col in base if col in df.columns]


# Purpose: Build numeric preprocessing for models.
# Input: feature-name list.
# Output: imputation and scaling ColumnTransformer.
def numeric_preprocessor(features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                features,
            )
        ],
        remainder="drop",
    )


# Purpose: Train position-group classification models.
# Input: featured latest-season DataFrame.
# Output: metrics table, logistic model, and scored players.
def run_classification(df: pd.DataFrame) -> tuple[pd.DataFrame, Pipeline, pd.DataFrame]:
    """Compare position_group classifiers and return scored latest-season players."""
    ranking_frame = analysis_frame(df)
    work = ranking_frame[ranking_frame["position_group"] != "Unknown"].copy()
    features = classification_features(work)
    X = work[features]
    y = work["position_group"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=42, class_weight="balanced"),
        "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42),
    }

    rows = []
    fitted: dict[str, Pipeline] = {}
    for name, model in models.items():
        pipe = Pipeline([("preprocess", numeric_preprocessor(features)), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision_weighted": precision_score(y_test, pred, average="weighted", zero_division=0),
                "recall_weighted": recall_score(y_test, pred, average="weighted", zero_division=0),
                "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
            }
        )
        fitted[name] = pipe

    metrics = pd.DataFrame(rows).sort_values("f1_weighted", ascending=False)
    logistic = fitted["Logistic Regression"]
    labels = sorted(y.unique())
    pred = logistic.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=labels)
    plot_confusion_matrix(cm, labels)
    plot_classification_metrics(metrics)
    save_logistic_coefficients(logistic, features)

    scored = ranking_frame.copy()
    return metrics, logistic, scored


# Purpose: Train scoring regression models.
# Input: featured DataFrame and optional output prefix.
# Output: regression metrics and comparison figure.
def run_regression(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Train scoring-output regressors and save the stage-aware comparison figure."""
    work = analysis_frame(df)
    features = regression_features(work)
    X = work[features]
    y = work["pts"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=400, random_state=42),
    }
    rows = []
    for name, model in models.items():
        pipe = Pipeline([("preprocess", numeric_preprocessor(features)), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "mae": mean_absolute_error(y_test, pred),
                "rmse": mean_squared_error(y_test, pred) ** 0.5,
                "r2": r2_score(y_test, pred),
            }
        )
    metrics = pd.DataFrame(rows).sort_values("rmse")
    plot_regression_metrics(metrics, prefix=prefix)
    return metrics


# Purpose: Cluster players into statistical role groups.
# Input: featured DataFrame and optional output prefix.
# Output: clustered players, profiles, and silhouette scores.
def run_kmeans(df: pd.DataFrame, prefix: str = "") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cluster player styles and save stage-aware PCA and profile figures."""
    work = analysis_frame(df)
    features = [
        col
        for col in [
            "ppg",
            "rpg",
            "apg",
            "spg",
            "bpg",
            "tov_pg",
            "pts_per_min",
            "assist_turnover_ratio",
            "shooting_efficiency",
            "three_point_rate",
        ]
        if col in work.columns
    ]
    X = work[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    scaled = StandardScaler().fit_transform(X)

    scores = []
    upper = min(7, len(work) - 1)
    for k in range(2, upper):
        labels = KMeans(n_clusters=k, n_init=30, random_state=42).fit_predict(scaled)
        scores.append({"k": k, "silhouette": silhouette_score(scaled, labels)})
    score_df = pd.DataFrame(scores)
    best_k = int(score_df.sort_values("silhouette", ascending=False).iloc[0]["k"])
    selected_k = REPORT_CLUSTER_K if REPORT_CLUSTER_K in set(score_df["k"]) else best_k
    score_df["technical_best"] = score_df["k"].eq(best_k)
    score_df["selected_for_report"] = score_df["k"].eq(selected_k)
    labels = KMeans(n_clusters=selected_k, n_init=50, random_state=42).fit_predict(scaled)
    clustered = work.copy()
    clustered["cluster"] = labels
    profiles = clustered.groupby("cluster")[features].mean().round(3).reset_index()
    profiles["count"] = clustered.groupby("cluster").size().values
    profiles["cluster_role"] = profiles.apply(assign_cluster_role, axis=1)

    plot_kmeans_pca(scaled, labels, selected_k, prefix=prefix)
    plot_cluster_heatmap(profiles, features, prefix=prefix)
    return clustered, profiles, score_df


# Purpose: Name each cluster with a readable role.
# Input: one cluster-profile row.
# Output: short basketball role label.
def assign_cluster_role(row: pd.Series) -> str:
    if row.get("ppg", 0) < 10 and row.get("apg", 0) < 3 and row.get("rpg", 0) < 5:
        return "Role or low-usage players"
    if row.get("rpg", 0) >= row.get("ppg", 0) * 0.45 and row.get("bpg", 0) >= 0.5:
        return "Interior rebound/defense players"
    if row.get("ppg", 0) >= 16 and row.get("apg", 0) >= 4:
        return "Star scorers and creators"
    if row.get("three_point_rate", 0) >= 3.5 and row.get("ppg", 0) >= 8:
        return "Perimeter scoring role players"
    if row.get("apg", 0) >= max(row.get("ppg", 0) * 0.35, row.get("rpg", 0)):
        return "Playmakers"
    return "Balanced rotation players"


# Purpose: Document engineered variable meanings.
# Input: fixed feature definitions.
# Output: feature_dictionary.csv table.
def write_feature_dictionary() -> pd.DataFrame:
    rows = [
        ("ppg", "Points per game", "score, classification, clustering"),
        ("rpg", "Rebounds per game", "score, classification, clustering"),
        ("apg", "Assists per game", "score, classification, clustering"),
        ("spg", "Steals per game", "score, classification, clustering"),
        ("bpg", "Blocks per game", "score, classification, clustering"),
        ("tov_pg", "Turnovers per game", "score penalty, classification, clustering"),
        ("pts_per_min", "Scoring efficiency by playing time", "score, classification, clustering"),
        ("assist_turnover_ratio", "Playmaking control proxy", "classification, clustering"),
        ("shooting_efficiency", "Effective or field-goal shooting efficiency", "score, classification, clustering"),
        ("three_point_rate", "Three-point attempts per game or share of attempts", "classification, clustering"),
        ("position_group", "Broad position label derived from raw pos using C > F > G priority", "classification target"),
        ("best_player_score", "Transparent weighted composite score for ranking", "ranking only"),
        ("elite_player", "Top 25 percent by best_player_score", "ranking label only"),
    ]
    table = pd.DataFrame(rows, columns=["feature", "meaning", "usage"])
    table.to_csv(TABLE_DIR / "feature_dictionary.csv", index=False)
    return table


# Purpose: Build the final best-player table.
# Input: scored players and cluster assignments.
# Output: top ranked players with role context.
def top_players_table(scored: pd.DataFrame, clustered: pd.DataFrame) -> pd.DataFrame:
    cluster_cols = clustered[["player", "cluster"]].drop_duplicates("player")
    top = scored.merge(cluster_cols, on="player", how="left")
    cols = [
        "player",
        "team",
        "pos",
        "position_group",
        "age",
        "games",
        "minutes",
        "pts",
        "reb",
        "ast",
        "best_player_score",
        "elite_player",
        "cluster",
    ]
    cols = [col for col in cols if col in top.columns]
    top = top.sort_values("best_player_score", ascending=False)[cols]
    return top.head(15).round(4)


# Purpose: Compare original and latest seasons.
# Input: original and latest featured DataFrames.
# Output: summary comparison table.
def compare_seasons(original: pd.DataFrame, latest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, df in [("original_2022_23", original), ("latest_2025_26", latest)]:
        rows.append(
            {
                "dataset": label,
                "players": len(df),
                "avg_age": df["age"].mean(),
                "avg_ppg": df["ppg"].mean(),
                "median_ppg": df["ppg"].median(),
                "avg_rpg": df["rpg"].mean(),
                "avg_apg": df["apg"].mean(),
                "elite_threshold": df["best_player_score"].quantile(0.75),
            }
        )
    return pd.DataFrame(rows).round(3)



# Visualization helper functions.

# Purpose: Plot missing-value counts.
# Input: raw or stage-specific DataFrame.
# Output: PNG missing-value chart.
def plot_missing_values(df: pd.DataFrame, prefix: str = "", dataset_name: str = "Latest") -> None:
    missing = df.isna().sum().sort_values(ascending=False).head(15)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=missing.values, y=missing.index, color="#4C78A8")
    plt.title(f"Missing Values in {dataset_name} NBA Dataset")
    plt.xlabel("Missing cells")
    plt.ylabel("Column")
    plt.tight_layout()
    filename = f"{prefix}fig_missing_values.png" if prefix else "fig_missing_values_latest.png"
    plt.savefig(FIG_DIR / filename, dpi=180)
    plt.close()


# Purpose: Plot raw position counts.
# Input: featured DataFrame.
# Output: PNG position-distribution chart.
def plot_position_distribution(df: pd.DataFrame, prefix: str = "", dataset_name: str = "Latest") -> None:
    counts = df["pos"].value_counts().head(12)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=counts.index, y=counts.values, color="#59A14F")
    plt.title(f"{dataset_name} Player Position Distribution")
    plt.xlabel("Position")
    plt.ylabel("Players")
    plt.tight_layout()
    filename = f"{prefix}fig_position_distribution.png" if prefix else "fig_position_distribution_latest.png"
    plt.savefig(FIG_DIR / filename, dpi=180)
    plt.close()

# Purpose: Plot broad classification target counts.
# Input: DataFrame with position_group.
# Output: PNG Center/Forward/Guard chart.
def plot_target_distribution(df: pd.DataFrame, prefix: str = "", dataset_name: str = "Latest") -> None:
    labels = ["Center", "Forward", "Guard"]
    counts = df["position_group"].value_counts().reindex(labels, fill_value=0)
    plt.figure(figsize=(6, 4))
    sns.barplot(x=labels, y=counts.values, palette=["#4C78A8", "#F28E2B", "#59A14F"], hue=labels, legend=False)
    plt.title(f"{dataset_name} Position Group Distribution")
    plt.xlabel("Position group")
    plt.ylabel("Players")
    plt.tight_layout()
    filename = f"{prefix}fig_target_distribution.png" if prefix else "fig_target_distribution_latest.png"
    plt.savefig(FIG_DIR / filename, dpi=180)
    plt.close()

# Purpose: Plot classifier performance metrics.
# Input: classification metrics table.
# Output: PNG grouped metric chart.
def plot_classification_metrics(metrics: pd.DataFrame) -> None:
    plot_df = metrics.melt(
        id_vars="model",
        value_vars=["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
    )
    plt.figure(figsize=(11, 5))
    sns.barplot(data=plot_df, x="model", y="value", hue="variable")
    plt.ylim(0, 1.05)
    plt.title("Position Group Classification Model Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.legend(title="Metric", ncol=3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_classification_model_comparison.png", dpi=180)
    plt.close()


# Purpose: Plot regression model errors.
# Input: regression metrics table and optional prefix.
# Output: PNG MAE/RMSE comparison chart.
def plot_regression_metrics(metrics: pd.DataFrame, prefix: str = "") -> None:
    plot_df = metrics.melt(id_vars="model", value_vars=["mae", "rmse"])
    plt.figure(figsize=(9, 5))
    sns.barplot(data=plot_df, x="model", y="value", hue="variable")
    plt.title("Regression Error Comparison")
    plt.xlabel("Model")
    plt.ylabel("Error in points per game")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{prefix}fig_regression_model_comparison.png", dpi=180)
    plt.close()


# Purpose: Plot classification error patterns.
# Input: confusion matrix and class labels.
# Output: PNG confusion-matrix chart.
def plot_confusion_matrix(cm: np.ndarray, labels: list[str]) -> None:
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Logistic Regression Position Group Confusion Matrix")
    plt.xlabel("Predicted position group")
    plt.ylabel("Actual position group")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_logistic_confusion_matrix.png", dpi=180)
    plt.close()


# Purpose: Save model interpretability evidence.
# Input: fitted logistic pipeline and feature names.
# Output: coefficient CSV and PNG coefficient chart.
def save_logistic_coefficients(pipe: Pipeline, features: list[str]) -> None:
    model = pipe.named_steps["model"]
    rows = []
    for class_name, coefs in zip(model.classes_, model.coef_):
        for feature, coefficient in zip(features, coefs):
            rows.append({"class": class_name, "feature": feature, "coefficient": coefficient})
    table = pd.DataFrame(rows)
    table["abs_coefficient"] = table["coefficient"].abs()
    table = table.sort_values("abs_coefficient", ascending=False)
    table.to_csv(TABLE_DIR / "logistic_coefficients.csv", index=False)

    plt.figure(figsize=(9, 6))
    plot_df = table.head(12).copy()
    plot_df["label"] = plot_df["class"] + ": " + plot_df["feature"]
    plot_df = plot_df.sort_values("coefficient")
    colors = ["#E15759" if v > 0 else "#4C78A8" for v in plot_df["coefficient"]]
    plt.barh(plot_df["label"], plot_df["coefficient"], color=colors)
    plt.title("Top Position Group Logistic Regression Coefficients")
    plt.xlabel("Coefficient")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_logistic_coefficients.png", dpi=180)
    plt.close()


# Purpose: Visualize clusters in PCA space.
# Input: scaled features, cluster labels, K value, and prefix.
# Output: PNG PCA cluster scatter plot.
def plot_kmeans_pca(scaled: np.ndarray, labels: np.ndarray, best_k: int, prefix: str = "") -> None:
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(scaled)
    plot_df = pd.DataFrame({"pc1": xy[:, 0], "pc2": xy[:, 1], "cluster": labels.astype(str)})
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=plot_df, x="pc1", y="pc2", hue="cluster", palette="tab10", s=55)
    plt.title(f"KMeans Player Clusters (k={best_k})")
    plt.xlabel("PCA component 1")
    plt.ylabel("PCA component 2")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{prefix}fig_kmeans_pca.png", dpi=180)
    plt.close()


# Purpose: Show cluster feature profiles.
# Input: cluster profiles and feature list.
# Output: PNG standardized profile heatmap.
def plot_cluster_heatmap(profiles: pd.DataFrame, features: list[str], prefix: str = "") -> None:
    matrix = profiles.set_index("cluster")[features]
    scaled = (matrix - matrix.mean()) / matrix.std(ddof=0).replace(0, np.nan)
    scaled = scaled.fillna(0)
    plt.figure(figsize=(11, 5))
    sns.heatmap(scaled, cmap="vlag", center=0, annot=True, fmt=".1f")
    plt.title("KMeans Cluster Profile Heatmap")
    plt.xlabel("Feature")
    plt.ylabel("Cluster")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{prefix}fig_cluster_profile_heatmap.png", dpi=180)
    plt.close()


# Purpose: Plot the best-player ranking.
# Input: top-player table.
# Output: PNG horizontal ranking chart.
def plot_top_players(top: pd.DataFrame) -> None:
    plot_df = top.head(10).sort_values("best_player_score")
    plt.figure(figsize=(9, 6))
    plt.barh(plot_df["player"], plot_df["best_player_score"], color="#F28E2B")
    plt.title("Top 10 Best Players by Composite Score")
    plt.xlabel("Composite score")
    plt.ylabel("Player")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_top_players.png", dpi=180)
    plt.close()


# Purpose: Normalize percentage fields for transfer learning across data sources.
# Input: numeric Series that may use 0-1 or 0-100 percentage scale.
# Output: Series on a comparable 0-1 scale.
def normalize_percent_scale(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    if values.quantile(0.95) > 1.5:
        return values / 100
    return values


# Purpose: Build comparable transfer-learning columns for original-to-latest validation.
# Input: featured DataFrame from either the original or latest season.
# Output: analysis frame with source-stable rate and per-game features.
def transfer_learning_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create comparable features before training on one season and testing on another."""
    work = analysis_frame(df).copy()
    minute_values = pd.to_numeric(work["minutes"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    if minute_values.median() > 100:
        work["mpg_transfer"] = safe_div(work["minutes"], work["games"])
    else:
        work["mpg_transfer"] = minute_values
    work["fg3_pct_transfer"] = normalize_percent_scale(work.get("fg3_pct", pd.Series(0, index=work.index)))
    work["ft_pct_transfer"] = normalize_percent_scale(work.get("ft_pct", pd.Series(0, index=work.index)))
    work["shooting_efficiency_transfer"] = normalize_percent_scale(work.get("shooting_efficiency", pd.Series(0, index=work.index)))
    work["assist_turnover_ratio_transfer"] = safe_div(work["apg"], work["tov_pg"] + 1)
    return work


# Purpose: Select shared numeric features while preventing target leakage.
# Input: prepared train/test frames plus excluded columns.
# Output: stable feature list available in both seasons.
def shared_transfer_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    exclusions: set[str],
) -> list[str]:
    candidates = [
        "age",
        "games",
        "mpg_transfer",
        "fg3_pct_transfer",
        "ft_pct_transfer",
        "shooting_efficiency_transfer",
        "ppg",
        "rpg",
        "apg",
        "spg",
        "bpg",
        "tov_pg",
        "pts_per_min",
        "reb_per_min",
        "ast_per_min",
        "assist_turnover_ratio_transfer",
        "starter_rate",
    ]
    return [
        col
        for col in candidates
        if col in train.columns
        and col in test.columns
        and col not in exclusions
        and pd.api.types.is_numeric_dtype(train[col])
        and pd.api.types.is_numeric_dtype(test[col])
    ]


# Purpose: Compute Top-10 overlap between actual and predicted rankings.
# Input: prediction table plus actual/predicted score column names.
# Output: overlap count and share.
def top10_overlap(predictions: pd.DataFrame, actual_col: str, predicted_col: str) -> tuple[int, float]:
    actual_top = set(predictions.nlargest(10, actual_col)["player"])
    predicted_top = set(predictions.nlargest(10, predicted_col)["player"])
    count = len(actual_top & predicted_top)
    return count, count / 10


# Purpose: Save prediction figures with a consistent academic visual style.
# Input: active Matplotlib figure and output filename.
# Output: high-DPI PNG written to outputs/prediction/figures.
def save_prediction_figure(filename: str) -> None:
    sns.despine()
    plt.tight_layout()
    plt.savefig(PREDICTION_FIG_DIR / filename, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close()


# Purpose: Plot actual versus predicted PPG for the best transfer regressor.
# Input: best-model prediction table.
# Output: Nature-style actual-vs-predicted PNG.
def plot_cross_season_actual_vs_predicted_ppg(predictions: pd.DataFrame, model_name: str) -> None:
    plt.figure(figsize=(6.8, 5.2))
    sns.scatterplot(data=predictions, x="actual_ppg", y="predicted_ppg", color="#2F5D8C", s=42, edgecolor="white", linewidth=0.4)
    upper = max(predictions["actual_ppg"].max(), predictions["predicted_ppg"].max())
    plt.plot([0, upper], [0, upper], color="#8C8C8C", linestyle="--", linewidth=1.2)
    plt.title(f"Cross-season PPG transfer: {model_name}")
    plt.xlabel("Actual 2025-26 PPG")
    plt.ylabel("Predicted 2025-26 PPG from 2022-23 patterns")
    save_prediction_figure("01_actual_vs_predicted_ppg.png")


# Purpose: Plot PPG prediction errors for the best transfer regressor.
# Input: best-model prediction table.
# Output: Nature-style error distribution PNG.
def plot_cross_season_ppg_error_distribution(predictions: pd.DataFrame, model_name: str) -> None:
    plt.figure(figsize=(6.8, 4.6))
    sns.histplot(predictions["error"], bins=24, color="#5E88B0", edgecolor="white")
    plt.axvline(0, color="#A23B3B", linestyle="--", linewidth=1.2)
    plt.title(f"PPG prediction error distribution: {model_name}")
    plt.xlabel("Predicted PPG minus actual PPG")
    plt.ylabel("Player count")
    save_prediction_figure("02_ppg_error_distribution.png")


# Purpose: Plot actual versus predicted composite score for the best transfer model.
# Input: best-model score prediction table.
# Output: Nature-style actual-vs-predicted score PNG.
def plot_cross_season_actual_vs_predicted_score(predictions: pd.DataFrame, model_name: str) -> None:
    plt.figure(figsize=(6.8, 5.2))
    sns.scatterplot(data=predictions, x="actual_best_player_score", y="predicted_best_player_score", color="#7A6F9B", s=42, edgecolor="white", linewidth=0.4)
    lower = min(predictions["actual_best_player_score"].min(), predictions["predicted_best_player_score"].min())
    upper = max(predictions["actual_best_player_score"].max(), predictions["predicted_best_player_score"].max())
    plt.plot([lower, upper], [lower, upper], color="#8C8C8C", linestyle="--", linewidth=1.2)
    plt.title(f"Cross-season score transfer: {model_name}")
    plt.xlabel("Actual 2025-26 best_player_score")
    plt.ylabel("Predicted 2025-26 best_player_score")
    save_prediction_figure("03_actual_vs_predicted_score.png")


# Purpose: Plot Top-10 overlap across cross-season ranking tasks.
# Input: combined regression and score metrics.
# Output: Nature-style Top-10 overlap PNG.
def plot_cross_season_top10_overlap(metrics: pd.DataFrame) -> None:
    plot_df = metrics[["task", "model", "top10_overlap_rate"]].copy()
    plot_df["label"] = plot_df["task"].str.replace("_", " ").str.title() + "\n" + plot_df["model"]
    plt.figure(figsize=(7.4, 4.8))
    sns.barplot(data=plot_df, x="top10_overlap_rate", y="label", color="#C8A24A")
    plt.xlim(0, 1)
    plt.title("Top-10 overlap: predicted ranking vs actual 2025-26")
    plt.xlabel("Top-10 overlap rate")
    plt.ylabel("")
    save_prediction_figure("04_top10_overlap.png")


# Purpose: Plot Spearman rank correlation across transfer regression tasks.
# Input: combined regression and score metrics.
# Output: Nature-style rank-correlation PNG.
def plot_cross_season_rank_correlation(metrics: pd.DataFrame) -> None:
    plot_df = metrics[["task", "model", "spearman_rank_corr"]].copy()
    plot_df["label"] = plot_df["task"].str.replace("_", " ").str.title() + "\n" + plot_df["model"]
    plt.figure(figsize=(7.4, 4.8))
    sns.barplot(data=plot_df, x="spearman_rank_corr", y="label", color="#3B7A57")
    plt.xlim(-1, 1)
    plt.axvline(0, color="#8C8C8C", linewidth=1)
    plt.title("Rank transfer: predicted order vs actual 2025-26 order")
    plt.xlabel("Spearman rank correlation")
    plt.ylabel("")
    save_prediction_figure("05_rank_correlation.png")


# Purpose: Plot cross-season position-group confusion matrix for Logistic Regression.
# Input: confusion matrix and class labels.
# Output: Nature-style confusion matrix PNG.
def plot_cross_season_position_confusion_matrix(cm: np.ndarray, labels: list[str]) -> None:
    plt.figure(figsize=(5.8, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=labels, yticklabels=labels, linewidths=0.5, linecolor="white")
    plt.title("Cross-season position-group transfer\nLogistic Regression")
    plt.xlabel("Predicted 2025-26 position group")
    plt.ylabel("Actual 2025-26 position group")
    save_prediction_figure("06_position_confusion_matrix.png")


# Purpose: Write a catalog explaining prediction-validation figures.
# Input: fixed figure metadata.
# Output: Markdown catalog for report reference.
def write_prediction_figure_catalog() -> None:
    content = """# Cross-season Prediction Figure Catalog

These figures test whether patterns learned from the 2022-23 player table transfer to the actual 2025-26 player table. They support prediction validation, not a claim of perfect future forecasting.

| file | analytical question | interpretation boundary |
|---|---|---|
| 01_actual_vs_predicted_ppg.png | How close are predicted and actual 2025-26 PPG values? | This validates scoring transfer on available latest-season data, not live future prediction. |
| 02_ppg_error_distribution.png | Are PPG errors centered near zero or systematically biased? | Error spread can reflect roster role changes and source differences. |
| 03_actual_vs_predicted_score.png | Can historical patterns transfer to the engineered best_player_score? | The score is project-defined, not an official NBA value label. |
| 04_top10_overlap.png | Do predicted top players overlap with actual top players? | Top-10 overlap is stricter than average error and can be low even when rank correlation is useful. |
| 05_rank_correlation.png | Does the predicted ordering resemble the actual ordering? | Spearman correlation evaluates ranking order, not exact value accuracy. |
| 06_position_confusion_matrix.png | Can a classifier trained on 2022-23 recognize 2025-26 position groups? | Position transfer measures statistical role signals, not player quality. |
"""
    (PREDICTION_FIG_DIR / "figure_catalog.md").write_text(content, encoding="utf-8")


# Purpose: Train on 2022-23 and validate against actual 2025-26 player outcomes.
# Input: original and latest featured DataFrames.
# Output: prediction-validation tables, figures, and summary files.
def run_cross_season_prediction(original_featured: pd.DataFrame, latest_featured: pd.DataFrame) -> pd.DataFrame:
    """Validate whether 2022-23 learned patterns transfer to actual 2025-26 data."""
    train = transfer_learning_frame(original_featured)
    test = transfer_learning_frame(latest_featured)

    identity_cols = [col for col in ["player", "team", "pos", "position_group"] if col in test.columns]
    ppg_exclusions = {"pts", "ppg", "pts_per_min", "best_player_score", "elite_player", "position_group", "player", "team", "pos"}
    score_exclusions = {"best_player_score", "elite_player", "position_group", "player", "team", "pos"}
    class_exclusions = {"pos", "position_group", "best_player_score", "elite_player", "player", "team"}

    ppg_features = shared_transfer_features(train, test, ppg_exclusions)
    score_features = shared_transfer_features(train, test, score_exclusions)
    class_features = shared_transfer_features(train, test, class_exclusions)

    regression_models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=400, random_state=42),
    }
    ppg_prediction_tables = []
    ppg_metric_rows = []
    for name, model in regression_models.items():
        pipe = Pipeline([("preprocess", numeric_preprocessor(ppg_features)), ("model", model)])
        pipe.fit(train[ppg_features], train["ppg"])
        pred = pipe.predict(test[ppg_features])
        pred_table = test[identity_cols].copy()
        pred_table["model"] = name
        pred_table["actual_ppg"] = test["ppg"].values
        pred_table["predicted_ppg"] = pred
        pred_table["error"] = pred_table["predicted_ppg"] - pred_table["actual_ppg"]
        pred_table["abs_error"] = pred_table["error"].abs()
        pred_table["actual_rank"] = pred_table["actual_ppg"].rank(ascending=False, method="min").astype(int)
        pred_table["predicted_rank"] = pred_table["predicted_ppg"].rank(ascending=False, method="min").astype(int)
        overlap_count, overlap_rate = top10_overlap(pred_table, "actual_ppg", "predicted_ppg")
        ppg_metric_rows.append(
            {
                "task": "ppg_prediction",
                "model": name,
                "mae": mean_absolute_error(pred_table["actual_ppg"], pred_table["predicted_ppg"]),
                "rmse": mean_squared_error(pred_table["actual_ppg"], pred_table["predicted_ppg"]) ** 0.5,
                "r2": r2_score(pred_table["actual_ppg"], pred_table["predicted_ppg"]),
                "spearman_rank_corr": pred_table["actual_ppg"].corr(pred_table["predicted_ppg"], method="spearman"),
                "top10_overlap_count": overlap_count,
                "top10_overlap_rate": overlap_rate,
                "n_train": len(train),
                "n_test": len(test),
                "feature_count": len(ppg_features),
            }
        )
        ppg_prediction_tables.append(pred_table)

    ppg_predictions = pd.concat(ppg_prediction_tables, ignore_index=True)
    ppg_metrics = pd.DataFrame(ppg_metric_rows).sort_values("rmse")
    ppg_predictions.round(6).to_csv(PREDICTION_TABLE_DIR / "cross_season_ppg_predictions.csv", index=False)
    ppg_metrics.round(6).to_csv(PREDICTION_TABLE_DIR / "cross_season_regression_metrics.csv", index=False)

    score_prediction_tables = []
    score_metric_rows = []
    for name, model in regression_models.items():
        pipe = Pipeline([("preprocess", numeric_preprocessor(score_features)), ("model", model)])
        pipe.fit(train[score_features], train["best_player_score"])
        pred = pipe.predict(test[score_features])
        pred_table = test[identity_cols].copy()
        pred_table["model"] = name
        pred_table["actual_best_player_score"] = test["best_player_score"].values
        pred_table["predicted_best_player_score"] = pred
        pred_table["error"] = pred_table["predicted_best_player_score"] - pred_table["actual_best_player_score"]
        pred_table["abs_error"] = pred_table["error"].abs()
        pred_table["actual_rank"] = pred_table["actual_best_player_score"].rank(ascending=False, method="min").astype(int)
        pred_table["predicted_rank"] = pred_table["predicted_best_player_score"].rank(ascending=False, method="min").astype(int)
        overlap_count, overlap_rate = top10_overlap(pred_table, "actual_best_player_score", "predicted_best_player_score")
        score_metric_rows.append(
            {
                "task": "score_prediction",
                "model": name,
                "mae": mean_absolute_error(pred_table["actual_best_player_score"], pred_table["predicted_best_player_score"]),
                "rmse": mean_squared_error(pred_table["actual_best_player_score"], pred_table["predicted_best_player_score"]) ** 0.5,
                "spearman_rank_corr": pred_table["actual_best_player_score"].corr(pred_table["predicted_best_player_score"], method="spearman"),
                "top10_overlap_count": overlap_count,
                "top10_overlap_rate": overlap_rate,
                "n_train": len(train),
                "n_test": len(test),
                "feature_count": len(score_features),
            }
        )
        score_prediction_tables.append(pred_table)

    score_predictions = pd.concat(score_prediction_tables, ignore_index=True)
    score_metrics = pd.DataFrame(score_metric_rows).sort_values("rmse")
    score_predictions.round(6).to_csv(PREDICTION_TABLE_DIR / "cross_season_score_predictions.csv", index=False)
    score_metrics.round(6).to_csv(PREDICTION_TABLE_DIR / "cross_season_score_metrics.csv", index=False)

    class_train = train[train["position_group"] != "Unknown"].copy()
    class_test = test[test["position_group"] != "Unknown"].copy()
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=42, class_weight="balanced"),
        "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42),
    }
    class_prediction_tables = []
    class_metric_rows = []
    logistic_cm = None
    logistic_labels = sorted(class_test["position_group"].unique())
    for name, model in classifiers.items():
        pipe = Pipeline([("preprocess", numeric_preprocessor(class_features)), ("model", model)])
        pipe.fit(class_train[class_features], class_train["position_group"])
        pred = pipe.predict(class_test[class_features])
        pred_table = class_test[[col for col in identity_cols if col in class_test.columns]].copy()
        pred_table["model"] = name
        pred_table["actual_position_group"] = class_test["position_group"].values
        pred_table["predicted_position_group"] = pred
        pred_table["correct"] = pred_table["actual_position_group"].eq(pred_table["predicted_position_group"])
        class_metric_rows.append(
            {
                "task": "position_group_transfer",
                "model": name,
                "accuracy": accuracy_score(class_test["position_group"], pred),
                "precision_weighted": precision_score(class_test["position_group"], pred, average="weighted", zero_division=0),
                "recall_weighted": recall_score(class_test["position_group"], pred, average="weighted", zero_division=0),
                "f1_weighted": f1_score(class_test["position_group"], pred, average="weighted", zero_division=0),
                "n_train": len(class_train),
                "n_test": len(class_test),
                "feature_count": len(class_features),
            }
        )
        class_prediction_tables.append(pred_table)
        if name == "Logistic Regression":
            logistic_cm = confusion_matrix(class_test["position_group"], pred, labels=logistic_labels)

    class_predictions = pd.concat(class_prediction_tables, ignore_index=True)
    class_metrics = pd.DataFrame(class_metric_rows).sort_values("f1_weighted", ascending=False)
    class_predictions.to_csv(PREDICTION_TABLE_DIR / "cross_season_position_predictions.csv", index=False)
    class_metrics.round(6).to_csv(PREDICTION_TABLE_DIR / "cross_season_classification_metrics.csv", index=False)

    best_ppg = ppg_metrics.iloc[0]
    best_score = score_metrics.iloc[0]
    best_class = class_metrics.iloc[0]
    summary = pd.DataFrame(
        [
            {
                "task": "ppg_prediction",
                "best_model": best_ppg["model"],
                "primary_metric": "rmse",
                "primary_value": best_ppg["rmse"],
                "secondary_metric": "spearman_rank_corr",
                "secondary_value": best_ppg["spearman_rank_corr"],
                "top10_overlap_rate": best_ppg["top10_overlap_rate"],
                "interpretation": "Historical scoring patterns are evaluated against actual 2025-26 PPG; lower RMSE and higher rank correlation indicate stronger transfer.",
            },
            {
                "task": "score_prediction",
                "best_model": best_score["model"],
                "primary_metric": "rmse",
                "primary_value": best_score["rmse"],
                "secondary_metric": "spearman_rank_corr",
                "secondary_value": best_score["spearman_rank_corr"],
                "top10_overlap_rate": best_score["top10_overlap_rate"],
                "interpretation": "This validates transfer of the project-defined best_player_score, not an official NBA quality label.",
            },
            {
                "task": "position_group_transfer",
                "best_model": best_class["model"],
                "primary_metric": "f1_weighted",
                "primary_value": best_class["f1_weighted"],
                "secondary_metric": "accuracy",
                "secondary_value": best_class["accuracy"],
                "top10_overlap_rate": np.nan,
                "interpretation": "Cross-season classification measures whether box-score profiles preserve positional signals from 2022-23 to 2025-26.",
            },
        ]
    )
    summary.round(6).to_csv(PREDICTION_TABLE_DIR / "cross_season_prediction_summary.csv", index=False)

    best_ppg_predictions = ppg_predictions[ppg_predictions["model"].eq(best_ppg["model"])].copy()
    best_score_predictions = score_predictions[score_predictions["model"].eq(best_score["model"])].copy()
    plot_cross_season_actual_vs_predicted_ppg(best_ppg_predictions, str(best_ppg["model"]))
    plot_cross_season_ppg_error_distribution(best_ppg_predictions, str(best_ppg["model"]))
    plot_cross_season_actual_vs_predicted_score(best_score_predictions, str(best_score["model"]))
    plot_cross_season_top10_overlap(pd.concat([ppg_metrics, score_metrics], ignore_index=True))
    plot_cross_season_rank_correlation(pd.concat([ppg_metrics, score_metrics], ignore_index=True))
    if logistic_cm is not None:
        plot_cross_season_position_confusion_matrix(logistic_cm, logistic_labels)
    write_prediction_figure_catalog()
    return summary


# Purpose: Reproduce 07NBA reference outputs.
# Input: original-season featured DataFrame.
# Output: reference tables and setup artifacts.
def run_reference_replication_outputs(df: pd.DataFrame) -> None:
    """Reproduce the 07NBA.pdf analysis tables and visualizations on original data."""
    ref = df.copy()
    ref["avg_points"] = safe_div(ref["pts"], ref["games"])
    ref["avg_rebounds"] = safe_div(ref["reb"], ref["games"])
    ref["avg_assists"] = safe_div(ref["ast"], ref["games"])
    ref["avg_fg_pct"] = ref["fg_pct"] / 100
    ref["avg_3p_pct"] = ref["fg3_pct"] / 100
    ref["win_rate"] = safe_div(ref["w"], ref["games"])
    ref["lose_rate"] = safe_div(ref["l"], ref["games"])
    ref["pts_per_minute"] = safe_div(ref["pts"], ref["minutes"])

    dataset_info = pd.DataFrame(
        {
            "column": ref.columns,
            "dtype": [str(ref[col].dtype) for col in ref.columns],
            "non_null": [int(ref[col].notna().sum()) for col in ref.columns],
            "null_count": [int(ref[col].isna().sum()) for col in ref.columns],
        }
    )
    dataset_info.to_csv(TABLE_DIR / "original_reference_dataset_info.csv", index=False)
    ref.head().to_csv(TABLE_DIR / "original_reference_dataset_head.csv", index=False)
    ref["pos"].value_counts().rename_axis("pos").reset_index(name="count").to_csv(
        TABLE_DIR / "original_reference_pos_counts.csv",
        index=False,
    )
    ref.to_csv(TABLE_DIR / "original_reference_cleaned_data.csv", index=False)

    team_stats = (
        ref.groupby("team", as_index=False)
        .agg(
            team_avg_points=("pts", lambda s: s.sum() / 82),
            team_avg_rebounds=("reb", lambda s: s.sum() / 82),
            team_avg_assists=("ast", lambda s: s.sum() / 82),
            team_avg_fg_pct=("avg_fg_pct", "mean"),
            team_avg_3p_pct=("avg_3p_pct", "mean"),
            team_win_rate=("win_rate", "mean"),
            team_lose_rate=("lose_rate", "mean"),
        )
        .sort_values("team_avg_points", ascending=False)
        .head(10)
        .round(4)
    )
    pos_stats = (
        ref.groupby("pos", as_index=False)
        .agg(
            pos_avg_points=("avg_points", "mean"),
            pos_avg_rebounds=("avg_rebounds", "mean"),
            pos_avg_assists=("avg_assists", "mean"),
            pos_avg_fg_pct=("avg_fg_pct", "mean"),
            pos_avg_3p_pct=("avg_3p_pct", "mean"),
        )
        .round(4)
    )
    age_stats = (
        ref.groupby("age", as_index=False)
        .agg(
            age_avg_points=("avg_points", "mean"),
            age_avg_rebounds=("avg_rebounds", "mean"),
            age_avg_assists=("avg_assists", "mean"),
            age_avg_fg_pct=("avg_fg_pct", "mean"),
            age_avg_3p_pct=("avg_3p_pct", "mean"),
        )
        .sort_values("age")
        .round(4)
    )

    team_top_scorers = (
        ref.sort_values(["team", "avg_points"], ascending=[True, False])
        .groupby("team", as_index=False)
        .head(1)[["team", "player", "avg_points"]]
        .sort_values("avg_points", ascending=False)
        .round(4)
    )
    pos_top_scorers = (
        ref.sort_values(["pos", "avg_points"], ascending=[True, False])
        .groupby("pos", as_index=False)
        .head(1)[["pos", "player", "avg_points"]]
        .sort_values("avg_points", ascending=False)
        .round(4)
    )
    age_top_scorers = (
        ref.sort_values(["age", "avg_points"], ascending=[True, False])
        .groupby("age", as_index=False)
        .head(1)[["age", "player", "avg_points"]]
        .sort_values("age")
        .round(4)
    )
    top_10_scorers = (
        ref.sort_values("avg_points", ascending=False)
        .head(10)[["player", "avg_points", "team", "pos", "age", "avg_rebounds", "avg_assists", "avg_fg_pct", "avg_3p_pct"]]
        .round(4)
    )
    player_avg_rebounds = ref.sort_values("avg_rebounds", ascending=False)[["player", "avg_rebounds"]].round(4)
    player_avg_assists = ref.sort_values("avg_assists", ascending=False)[["player", "avg_assists"]].round(4)
    player_pts_per_min = ref.sort_values("pts_per_minute", ascending=False)[["player", "pts_per_minute"]].round(4)
    player_shooting = ref.sort_values("avg_fg_pct", ascending=False)[["player", "avg_fg_pct", "avg_3p_pct"]].round(4)
    team_win_lose_rate = (
        ref.groupby("team", as_index=False)
        .agg(team_win_rate=("win_rate", "mean"), team_lose_rate=("lose_rate", "mean"))
        .sort_values("team_win_rate", ascending=False)
        .round(4)
    )

    tables = {
        "team_stats": team_stats,
        "pos_stats": pos_stats,
        "age_stats": age_stats,
        "team_top_scorers": team_top_scorers,
        "pos_top_scorers": pos_top_scorers,
        "age_top_scorers": age_top_scorers,
        "top_10_scorers": top_10_scorers,
        "player_avg_rebounds": player_avg_rebounds,
        "player_avg_assists": player_avg_assists,
        "player_pts_per_min": player_pts_per_min,
        "player_shooting": player_shooting,
        "team_win_lose_rate": team_win_lose_rate,
    }
    for name, table in tables.items():
        table.to_csv(TABLE_DIR / f"original_reference_{name}.csv", index=False)

    processed_cols = [
        "player",
        "team",
        "pos",
        "age",
        "avg_points",
        "avg_rebounds",
        "avg_assists",
        "avg_fg_pct",
        "avg_3p_pct",
        "win_rate",
        "lose_rate",
        "pts_per_minute",
    ]
    ref[processed_cols].round(4).to_csv(TABLE_DIR / "original_reference_processed_data.csv", index=False)
    write_reference_hdfs_equivalents()

    plot_reference_tables(team_stats, pos_stats, age_stats, team_top_scorers, pos_top_scorers, age_top_scorers, top_10_scorers, player_avg_rebounds, player_avg_assists, player_pts_per_min, team_win_lose_rate)
    write_reference_echarts(pos_stats)
    plot_reference_models(ref)
    write_reference_coverage_manifest()


# Purpose: Plot descriptive reference charts.
# Input: reproduced reference summary tables.
# Output: PNG charts for reference sections 6.1-6.11.
def plot_reference_tables(
    team_stats: pd.DataFrame,
    pos_stats: pd.DataFrame,
    age_stats: pd.DataFrame,
    team_top_scorers: pd.DataFrame,
    pos_top_scorers: pd.DataFrame,
    age_top_scorers: pd.DataFrame,
    top_10_scorers: pd.DataFrame,
    player_avg_rebounds: pd.DataFrame,
    player_avg_assists: pd.DataFrame,
    player_pts_per_min: pd.DataFrame,
    team_win_lose_rate: pd.DataFrame,
) -> None:
    """Create the 07NBA.pdf section 6.1-6.11 replication charts."""
    sns.set(style="whitegrid")

    plt.figure(figsize=(14, 7))
    sns.kdeplot(team_stats["team_avg_points"], fill=True, label="Average Points")
    sns.kdeplot(team_stats["team_avg_rebounds"], fill=True, label="Average Rebounds")
    sns.kdeplot(team_stats["team_avg_assists"], fill=True, label="Average Assists")
    plt.title("Distribution of Average Points, Rebounds, and Assists per Team")
    plt.xlabel("Average")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_01_team_stats_distribution.png", dpi=180)
    plt.close()

    pos_melted = pos_stats.melt(
        id_vars="pos",
        value_vars=["pos_avg_points", "pos_avg_rebounds", "pos_avg_assists"],
        var_name="Metric",
        value_name="Value",
    )
    plt.figure(figsize=(12, 6))
    sns.barplot(x="pos", y="Value", hue="Metric", data=pos_melted)
    plt.title("Average Points, Rebounds, and Assists per Position")
    plt.xlabel("Position")
    plt.ylabel("Average")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_02_pos_stats_bar.png", dpi=180)
    plt.close()

    plt.figure(figsize=(12, 6))
    sns.barplot(x="age", y="age_avg_points", data=age_stats, color="blue", label="Points")
    sns.barplot(x="age", y="age_avg_rebounds", data=age_stats, color="green", label="Rebounds")
    sns.barplot(x="age", y="age_avg_assists", data=age_stats, color="red", label="Assists")
    plt.title("Average Points, Rebounds, and Assists per Age Group")
    plt.xlabel("Age")
    plt.ylabel("Average")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_03_age_stats_bar.png", dpi=180)
    plt.close()

    plt.figure(figsize=(14, 7))
    sns.barplot(x="team", y="avg_points", data=team_top_scorers, palette=sns.color_palette("husl", len(team_top_scorers)), hue="team", legend=False)
    plt.title("Top Scorers per Team")
    plt.xlabel("Team")
    plt.ylabel("Average Points")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_04_team_top_scorers.png", dpi=180)
    plt.close()

    plt.figure(figsize=(12, 6))
    sns.barplot(x="pos", y="avg_points", data=pos_top_scorers, palette=sns.color_palette("Set2", len(pos_top_scorers)), hue="pos", legend=False)
    plt.title("Top Scorers per Position")
    plt.xlabel("Position")
    plt.ylabel("Average Points")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_05_pos_top_scorers.png", dpi=180)
    plt.close()

    plt.figure(figsize=(14, 7))
    sns.barplot(x="age", y="avg_points", data=age_top_scorers, color="blue")
    plt.title("Top Scorers per Age Group")
    plt.xlabel("Age")
    plt.ylabel("Average Points")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_06_age_top_scorers.png", dpi=180)
    plt.close()

    plt.figure(figsize=(14, 7))
    sns.barplot(x="player", y="avg_points", data=top_10_scorers, color="purple")
    plt.title("Top 10 Scorers")
    plt.xlabel("Player Name")
    plt.ylabel("Average Points")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_07_top_10_scorers.png", dpi=180)
    plt.close()

    plot_reference_pie(player_avg_rebounds["avg_rebounds"], [0, 2, 4, 6, 8, 10, np.inf], ["0-2", "2-4", "4-6", "6-8", "8-10", "10+"], "Distribution of Average Rebounds per Player", "Set3", "original_reference_08_rebounds_distribution.png")
    plot_reference_pie(player_avg_assists["avg_assists"], [0, 2, 4, 6, 8, 10, np.inf], ["0-2", "2-4", "4-6", "6-8", "8-10", "10+"], "Distribution of Average Assists per Player", "Set2", "original_reference_09_assists_distribution.png")
    plot_reference_pie(player_pts_per_min["pts_per_minute"], [0, 0.2, 0.4, 0.6, 0.8, 1, np.inf], ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1", "1+"], "Distribution of Points per Minute per Player", "Set1", "original_reference_10_pts_per_min_distribution.png")

    rate_melted = team_win_lose_rate.melt(
        id_vars="team",
        value_vars=["team_win_rate", "team_lose_rate"],
        var_name="Metric",
        value_name="Value",
    )
    plt.figure(figsize=(14, 7))
    sns.barplot(x="team", y="Value", hue="Metric", data=rate_melted)
    plt.title("Win Rate and Lose Rate per Team")
    plt.xlabel("Team")
    plt.ylabel("Rate")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_11_team_win_lose_rate.png", dpi=180)
    plt.close()


# Purpose: Plot binned reference pie charts.
# Input: values, bins, labels, title, palette, and filename.
# Output: PNG pie chart.
def plot_reference_pie(values: pd.Series, bins: list[float], labels: list[str], title: str, palette: str, filename: str) -> None:
    """Create a binned pie chart matching the 07NBA.pdf style."""
    counts = pd.cut(values, bins=bins, labels=labels, right=False).value_counts().sort_index()
    plt.figure(figsize=(8, 8))
    plt.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=140, colors=sns.color_palette(palette))
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=180)
    plt.close()


# Purpose: Save the reference ECharts visualization.
# Input: position statistics table.
# Output: standalone HTML chart file.
def write_reference_echarts(pos_stats: pd.DataFrame) -> None:
    """Write the ECharts HTML file used by the reference document for position stats."""
    metrics = ["pos_avg_points", "pos_avg_rebounds", "pos_avg_assists"]
    config = {
        "tooltip": {"trigger": "axis"},
        "legend": {"data": metrics},
        "xAxis": {"type": "category", "data": pos_stats["pos"].tolist()},
        "yAxis": {"type": "value"},
        "series": [
            {"name": metric, "type": "bar", "data": pos_stats[metric].round(4).tolist()}
            for metric in metrics
        ],
    }
    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Position Stats ECharts</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts/dist/echarts.min.js"></script>
</head>
<body>
  <div id="main" style="width: 100%; height: 600px;"></div>
  <script type="text/javascript">
    var chartDom = document.getElementById('main');
    var myChart = echarts.init(chartDom);
    var option = {json.dumps(config, indent=4)};
    myChart.setOption(option);
  </script>
</body>
</html>
"""
    (FIG_DIR / "original_reference_02_pos_stats_echarts.html").write_text(html, encoding="utf-8")


# Purpose: Record local equivalents for HDFS/Spark steps.
# Input: fixed explanatory text.
# Output: TXT command-equivalence note.
def write_reference_hdfs_equivalents() -> None:
    """Record the Spark/HDFS commands from 07NBA.pdf and the local equivalent."""
    content = """07NBA.pdf HDFS/Spark storage code and local reproduction note

The reference document stores cleaned_data.csv in HDFS with commands such as:

cd /usr/local/hadoop
./sbin/start-dfs.sh
./bin/hdfs dfs -mkdir -p /usr/local/hadoop
./bin/hdfs dfs -put cleaned_data.csv /usr/local/hadoop/clean_data_final.csv
./bin/hdfs dfs -ls /usr/local/hadoop/clean_data_final.csv

This course package reproduces the analytical code path locally because the NBA
player table is small. The local equivalents are:

data/raw/original_2022_23_kaggle.csv
outputs/tables/original_reference_cleaned_data.csv
outputs/tables/original_reference_processed_data.csv

The Spark DataFrame groupBy/agg/window/model operations in the PDF are reproduced
with Pandas groupby/rank and scikit-learn LinearRegression/KMeans outputs.
"""
    (FIG_DIR / "original_reference_hdfs_command_equivalents.txt").write_text(content, encoding="utf-8")


# Purpose: Reproduce reference modeling visuals.
# Input: original reference DataFrame.
# Output: regression, correlation, prediction, and KMeans charts.
def plot_reference_models(ref: pd.DataFrame) -> None:
    """Reproduce the 07NBA.pdf section 5.1-5.3 and 6.12-6.13 model visuals."""
    # 5.1: Linear regression relationships: rebounds -> wins, assists -> turnovers.
    relationship_rows = []
    plt.figure(figsize=(14, 7))
    for idx, (x_col, y_col, title, x_label, y_label) in enumerate(
        [
            ("reb", "w", "Rebounds vs. Victories", "Rebounds", "Victories"),
            ("ast", "tov", "Assists vs. Turnovers", "Assists", "Turnovers"),
        ],
        start=1,
    ):
        X = ref[[x_col]].replace([np.inf, -np.inf], np.nan).fillna(0)
        y = ref[y_col].replace([np.inf, -np.inf], np.nan).fillna(0)
        model = LinearRegression().fit(X, y)
        pred = model.predict(X)
        relationship_rows.append(
            {
                "relationship": f"{x_col}_to_{y_col}",
                "r2": r2_score(y, pred),
                "rmse": mean_squared_error(y, pred) ** 0.5,
                "coefficient": float(model.coef_[0]),
                "intercept": float(model.intercept_),
            }
        )
        order = np.argsort(X[x_col].to_numpy())
        plt.subplot(1, 2, idx)
        plt.scatter(X[x_col], y, label="Actual Values", alpha=0.65)
        plt.plot(X[x_col].to_numpy()[order], pred[order], color="red", label="Regression Line")
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(title)
        plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_15_linear_relationships.png", dpi=180)
    plt.close()
    pd.DataFrame(relationship_rows).round(6).to_csv(TABLE_DIR / "original_reference_linear_relationship_metrics.csv", index=False)

    # 5.2: Correlation heatmap.
    corr_cols = [
        col
        for col in ["games", "w", "l", "minutes", "pts", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "pf", "fp", "dd2", "td3", "plus_minus"]
        if col in ref.columns
    ]
    corr = ref[corr_cols].corr(numeric_only=True)
    corr.to_csv(TABLE_DIR / "original_reference_correlation_matrix.csv")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    plt.figure(figsize=(11, 9))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=0.3, center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.5})
    plt.title("Reference Attribute Correlation Matrix")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_16_correlation_heatmap.png", dpi=180)
    plt.close()

    # 5.3: Linear prediction model for player points.
    feature_cols = [
        col
        for col in ref.select_dtypes(include=[np.number]).columns
        if col not in {"pts", "best_player_score", "elite_player"}
    ]
    X = ref[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = ref["pts"].replace([np.inf, -np.inf], np.nan).fillna(0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pred_model = LinearRegression().fit(X_train, y_train)
    pred = pred_model.predict(X_test)
    specific_player = ref[ref["player"].str.contains("Nikola Jokic", case=False, na=False)].head(1)
    if specific_player.empty:
        specific_player = ref.sort_values("pts", ascending=False).head(1)
    specific_prediction = pred_model.predict(
        specific_player[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    )[0]
    pd.DataFrame(
        [
            {
                "model": "Linear Regression",
                "mae": mean_absolute_error(y_test, pred),
                "mse": mean_squared_error(y_test, pred),
                "r2": r2_score(y_test, pred),
            }
        ]
    ).round(6).to_csv(TABLE_DIR / "original_reference_prediction_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "player": specific_player["player"].iloc[0],
                "actual_pts": specific_player["pts"].iloc[0],
                "predicted_pts": specific_prediction,
                "model": "Linear Regression",
                "pdf_step": "5.3 predict_points example",
            }
        ]
    ).round(4).to_csv(TABLE_DIR / "original_reference_specific_player_prediction.csv", index=False)
    plt.figure(figsize=(14, 7))
    sns.scatterplot(x=y_test, y=pred)
    sns.lineplot(x=y_test, y=y_test, color="red", linestyle="--")
    plt.xlabel("Actual Points")
    plt.ylabel("Predicted Points")
    plt.title("Actual vs Predicted Points")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_17_actual_vs_predicted_points.png", dpi=180)
    plt.close()

    # 6.12: KMeans on average points, rebounds, and assists.
    style_features = ref[["avg_points", "avg_rebounds", "avg_assists"]].replace([np.inf, -np.inf], np.nan).fillna(0)
    style_scaled = StandardScaler().fit_transform(style_features)
    style_clusters = KMeans(n_clusters=3, random_state=42, n_init=30).fit_predict(style_scaled)
    style_table = ref[["player", "avg_points", "avg_rebounds", "avg_assists"]].copy()
    style_table["cluster"] = style_clusters
    style_table.round(4).to_csv(TABLE_DIR / "original_reference_style_clusters.csv", index=False)
    plt.figure(figsize=(14, 7))
    sns.scatterplot(x="avg_points", y="avg_rebounds", hue=style_clusters.astype(str), palette="viridis", data=style_table, s=100)
    plt.title("K-means Clustering of Players based on Points and Rebounds")
    plt.xlabel("Average Points")
    plt.ylabel("Average Rebounds")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_12_kmeans_points_rebounds.png", dpi=180)
    plt.close()
    plt.figure(figsize=(14, 7))
    sns.scatterplot(x="avg_points", y="avg_assists", hue=style_clusters.astype(str), palette="viridis", data=style_table, s=100)
    plt.title("K-means Clustering of Players based on Points and Assists")
    plt.xlabel("Average Points")
    plt.ylabel("Average Assists")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_13_kmeans_points_assists.png", dpi=180)
    plt.close()

    # 6.13: KMeans on field-goal and three-point percentage.
    shooting_features = ref[["avg_fg_pct", "avg_3p_pct"]].replace([np.inf, -np.inf], np.nan).fillna(0)
    shooting_scaled = StandardScaler().fit_transform(shooting_features)
    shooting_clusters = KMeans(n_clusters=3, random_state=42, n_init=30).fit_predict(shooting_scaled)
    shooting_table = ref[["player", "avg_fg_pct", "avg_3p_pct"]].copy()
    shooting_table["new_cluster"] = shooting_clusters
    shooting_table.round(4).to_csv(TABLE_DIR / "original_reference_shooting_clusters.csv", index=False)
    plt.figure(figsize=(14, 7))
    sns.scatterplot(x="avg_fg_pct", y="avg_3p_pct", hue=shooting_clusters.astype(str), palette="coolwarm", data=shooting_table, s=100)
    plt.title("K-means Clustering of Players based on FG% and 3P%")
    plt.xlabel("Field Goal Percentage")
    plt.ylabel("3-Point Percentage")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "original_reference_14_kmeans_fg_3p.png", dpi=180)
    plt.close()


# Purpose: Map 07NBA code sections to reproduced artifacts.
# Input: fixed coverage mapping.
# Output: CSV coverage manifest.
def write_reference_coverage_manifest() -> None:
    """Map every major 07NBA.pdf code block to the Stage A reproduction output."""
    rows = [
        ("3.1", "read CSV, df.info(), df.head()", "original_reference_dataset_info.csv; original_reference_dataset_head.csv"),
        ("3.2", "drop missing values, remove duplicates, filter non-negative numeric fields, lowercase columns", "clean_featured_original_2022_23.csv; original_reference_cleaned_data.csv"),
        ("3.2", "position value counts", "original_reference_pos_counts.csv"),
        ("3.2", "add pts_per_minute and save cleaned data", "original_reference_processed_data.csv"),
        ("3.3", "HDFS mkdir/put/ls storage commands", "original_reference_hdfs_command_equivalents.txt"),
        ("4.1", "read cleaned data from HDFS/Spark", "original_reference_processed_data.csv"),
        ("4.2", "team average points, rebounds, assists, FG%, 3P%, win/loss rates", "original_reference_team_stats.csv"),
        ("4.3", "position average points, rebounds, assists, FG%, 3P%", "original_reference_pos_stats.csv"),
        ("4.4", "age average points, rebounds, assists, FG%, 3P%", "original_reference_age_stats.csv"),
        ("4.5", "top scorer per team", "original_reference_team_top_scorers.csv"),
        ("4.6", "top scorer per position", "original_reference_pos_top_scorers.csv"),
        ("4.7", "top scorer per age", "original_reference_age_top_scorers.csv"),
        ("4.8", "top 10 scorers", "original_reference_top_10_scorers.csv"),
        ("4.9", "player average rebounds", "original_reference_player_avg_rebounds.csv"),
        ("4.10", "player average assists", "original_reference_player_avg_assists.csv"),
        ("4.11", "player points per minute", "original_reference_player_pts_per_min.csv"),
        ("4.12", "player FG% and 3P% analysis", "original_reference_player_shooting.csv"),
        ("4.13", "team win rate and lose rate", "original_reference_team_win_lose_rate.csv"),
        ("5.1", "linear regression: rebounds vs victories and assists vs turnovers", "original_reference_linear_relationship_metrics.csv; original_reference_15_linear_relationships.png"),
        ("5.2", "correlation matrix heatmap", "original_reference_correlation_matrix.csv; original_reference_16_correlation_heatmap.png"),
        ("5.3", "linear prediction model for points, metrics, actual vs predicted, specific player prediction", "original_reference_prediction_metrics.csv; original_reference_specific_player_prediction.csv; original_reference_17_actual_vs_predicted_points.png"),
        ("6.1", "team stats distribution KDE", "original_reference_01_team_stats_distribution.png"),
        ("6.2", "position stats bar chart and ECharts HTML", "original_reference_02_pos_stats_bar.png; original_reference_02_pos_stats_echarts.html"),
        ("6.3", "age stats bar chart", "original_reference_03_age_stats_bar.png"),
        ("6.4", "top scorers per team chart", "original_reference_04_team_top_scorers.png"),
        ("6.5", "top scorers per position chart", "original_reference_05_pos_top_scorers.png"),
        ("6.6", "top scorers per age chart", "original_reference_06_age_top_scorers.png"),
        ("6.7", "top 10 scorers chart", "original_reference_07_top_10_scorers.png"),
        ("6.8", "average rebounds distribution pie", "original_reference_08_rebounds_distribution.png"),
        ("6.9", "average assists distribution pie", "original_reference_09_assists_distribution.png"),
        ("6.10", "points per minute distribution pie", "original_reference_10_pts_per_min_distribution.png"),
        ("6.11", "team win/loss rate bar chart", "original_reference_11_team_win_lose_rate.png"),
        ("6.12", "KMeans clusters on points/rebounds and points/assists", "original_reference_12_kmeans_points_rebounds.png; original_reference_13_kmeans_points_assists.png; original_reference_style_clusters.csv"),
        ("6.13", "KMeans clusters on FG% and 3P%", "original_reference_14_kmeans_fg_3p.png; original_reference_shooting_clusters.csv"),
    ]
    pd.DataFrame(rows, columns=["pdf_section", "pdf_code_block", "stage_a_output"]).to_csv(
        TABLE_DIR / "original_reference_pdf_code_coverage.csv",
        index=False,
    )


# Purpose: Write a report-ready Markdown summary.
# Input: quality logs, metrics, clusters, and ranking tables.
# Output: nba_project_summary.md.
def write_summary(
    quality: pd.DataFrame,
    season_compare: pd.DataFrame,
    class_metrics: pd.DataFrame,
    original_reg_metrics: pd.DataFrame,
    reg_metrics: pd.DataFrame,
    top_players: pd.DataFrame,
    original_cluster_profiles: pd.DataFrame,
    original_silhouette: pd.DataFrame,
    cluster_profiles: pd.DataFrame,
    silhouette: pd.DataFrame,
    feature_dictionary: pd.DataFrame,
    prediction_summary: pd.DataFrame,
) -> None:
    """Write a two-stage Markdown summary for the report and PPT."""
    # - outputs/reports/nba_project_summary.md
    best_classifier = class_metrics.iloc[0]
    best_original_regressor = original_reg_metrics.iloc[0]
    best_regressor = reg_metrics.iloc[0]
    original_best_k = int(original_silhouette.loc[original_silhouette["technical_best"], "k"].iloc[0])
    original_selected_k = int(original_silhouette.loc[original_silhouette["selected_for_report"], "k"].iloc[0])
    best_k = int(silhouette.loc[silhouette["technical_best"], "k"].iloc[0])
    selected_k = int(silhouette.loc[silhouette["selected_for_report"], "k"].iloc[0])
    top_names = ", ".join(top_players["player"].head(5).tolist())
    best_ppg_transfer = prediction_summary[prediction_summary["task"].eq("ppg_prediction")].iloc[0]
    best_score_transfer = prediction_summary[prediction_summary["task"].eq("score_prediction")].iloc[0]
    best_position_transfer = prediction_summary[prediction_summary["task"].eq("position_group_transfer")].iloc[0]

    content = f"""# NBA Player Data Analysis Summary

## Server decision

No server is required. The workflow uses local CSV files, Pandas, scikit-learn, and static figures. This reproduces the analytical workflow locally because the NBA player table is small; it does not claim to exactly reproduce a Spark/Hadoop runtime environment.

## Course requirement mapping

The project first reproduces the analytical workflow of the 07NBA document on the original 2022-23 dataset, including preprocessing, visualization, regression, and KMeans clustering.

The project then reruns and extends the workflow on the latest 2025-26 dataset, adding position_group classification and best-player ranking.

## Data sources

{quality.to_markdown(index=False)}

## Data and preprocessing results

{season_compare.to_markdown(index=False)}

Cleaning steps used in the reproducible script:

- standardized column names from Kaggle, Basketball Reference, Zenodo, or NBAstuffer style tables;
- deduplicated traded players by keeping total rows when available;
- filled numeric missing values with medians;
- removed invalid player rows such as non-positive games or impossible ages;
- built per-game, per-minute, efficiency, playmaking, and composite best-player features.

## Reference replication: 2022-23 original dataset

Stage A uses the original 2022-23 dataset to reproduce the reference workflow before any latest-season extension. Outputs are written with an `original_` prefix so they remain separate from the latest-season redo.

Original replication regression:

{original_reg_metrics.to_markdown(index=False)}

Best original replication regression model by RMSE: **{best_original_regressor['model']}**.

Original replication KMeans: technical best K by silhouette score is **{original_best_k}**. The report table uses **K={original_selected_k}** when available for role-level interpretation.

{original_cluster_profiles.to_markdown(index=False)}

## Latest season redo: 2025-26 dataset

Stage B reruns the same preprocessing, visualization, regression, and KMeans workflow on the latest dataset, then adds the classification and best-player ranking extension.

## Regression

Target: points per game (`pts`). Features exclude direct `pts` derivatives where possible and use minutes, games, efficiency, rebounds, assists, defense, turnover, and role indicators.

{reg_metrics.to_markdown(index=False)}

Best latest-season regression model by RMSE: **{best_regressor['model']}**.

## Classification

Latest only. Target: `position_group`, derived from raw player position labels with a deterministic C > F > G priority rule. Logistic Regression is the main interpretable model; Random Forest and MLP are comparison models.

{class_metrics.to_markdown(index=False)}

Best classification model by weighted F1: **{best_classifier['model']}**. The report should discuss accuracy, weighted precision, weighted recall, weighted F1, and the confusion matrix rather than accuracy alone.

Interpretation guardrail: classification now predicts `position_group`, not `elite_player`. This avoids the earlier circular-logic issue where `elite_player` was derived from `best_player_score` and then predicted from overlapping performance features. High classification performance means box-score profiles contain positional signals; it does not mean the model evaluates overall player quality. `elite_player` remains an engineered ranking label only.

## Feature dictionary

{feature_dictionary.to_markdown(index=False)}

## KMeans clustering

Technical best K by silhouette score: **{best_k}**. Report/PPT cluster table uses **K={selected_k}** because four groups produce more useful basketball roles while preserving the silhouette comparison in `kmeans_silhouette.csv`.

{cluster_profiles.to_markdown(index=False)}

Cluster roles are heuristic labels for presentation. They should be explained using the cluster profile table and PCA scatter figure.

## Best players

The top five players by transparent composite `best_player_score` are: **{top_names}**. Best players are ranked by `best_player_score`, not by classification probability.

{top_players.head(10).to_markdown(index=False)}

## Cross-season prediction validation

Stage C cross-season prediction validation trains models on the original 2022-23 featured data and tests them against the actual 2025-26 featured data. This section improves credibility by testing whether patterns learned from historical data transfer to the latest season. It does not claim perfect future prediction.

{prediction_summary.to_markdown(index=False)}

PPG transfer best model: **{best_ppg_transfer['best_model']}** with {best_ppg_transfer['primary_metric']} = **{best_ppg_transfer['primary_value']:.3f}** and Spearman rank correlation = **{best_ppg_transfer['secondary_value']:.3f}**.

Composite-score transfer best model: **{best_score_transfer['best_model']}** with {best_score_transfer['primary_metric']} = **{best_score_transfer['primary_value']:.3f}** and Spearman rank correlation = **{best_score_transfer['secondary_value']:.3f}**. This validates the project-defined `best_player_score`, not an official NBA player-quality label.

Position-group transfer best model: **{best_position_transfer['best_model']}** with weighted F1 = **{best_position_transfer['primary_value']:.3f}** and accuracy = **{best_position_transfer['secondary_value']:.3f}**. Classification accuracy here means broad position recognition, not player-quality evaluation.

Prediction-validation outputs are stored under `outputs/prediction/tables` and `outputs/prediction/figures`.

## Figures for report and PPT

- `original_fig_missing_values.png`
- `original_fig_position_distribution.png`
- `original_fig_target_distribution.png`
- `original_fig_regression_model_comparison.png`
- `original_fig_kmeans_pca.png`
- `original_fig_cluster_profile_heatmap.png`
- `fig_missing_values_latest.png`
- `fig_position_distribution_latest.png`
- `fig_target_distribution_latest.png`
- `fig_regression_model_comparison.png`
- `fig_classification_model_comparison.png`
- `fig_logistic_confusion_matrix.png`
- `fig_logistic_coefficients.png`
- `fig_kmeans_pca.png`
- `fig_cluster_profile_heatmap.png`
- `fig_top_players.png`
- `outputs/prediction/figures/01_actual_vs_predicted_ppg.png`
- `outputs/prediction/figures/02_ppg_error_distribution.png`
- `outputs/prediction/figures/03_actual_vs_predicted_score.png`
- `outputs/prediction/figures/04_top10_overlap.png`
- `outputs/prediction/figures/05_rank_correlation.png`
- `outputs/prediction/figures/06_position_confusion_matrix.png`
## 8-minute presentation outline

1. Research question and dataset: 1 minute.
2. Data cleaning and feature engineering: 1.5 minutes.
3. Regression and classification results: 2 minutes.
4. KMeans player types: 1.5 minutes.
5. Best players and findings: 1 minute.
6. Limitations and next steps: 1 minute.

## Acceptance checklist

- Original and latest data were both read and cleaned.
- Original 2022-23 data has separate regression, KMeans, and EDA outputs.
- Latest 2025-26 data has regression, classification, KMeans, and best-player ranking outputs.
- Classification outputs include more than accuracy.
- KMeans includes silhouette score and cluster profiles.
- Best players are ranked by transparent composite score, not raw points or classification probability alone.
- Cross-season prediction validation compares 2022-23-trained models against actual 2025-26 outcomes.
- Static tables and figures are ready for the report and presentation.
"""
    (REPORT_DIR / "nba_project_summary.md").write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


# Main pipeline orchestration.

# Purpose: Run the complete two-stage workflow.
# Input: parsed command-line arguments.
# Output: all cleaned data, tables, figures, and summaries.
def run_pipeline(args: argparse.Namespace) -> None:
    """Run Stage A replication first, then Stage B latest-season extension."""
    ensure_dirs()
    sns.set_theme(style="whitegrid")

    original_spec = DatasetSpec(
        label="original_2022_23",
        season_end=2023,
        output_name="original_2022_23_kaggle",
        source_url=KAGGLE_ORIGINAL_API,
    )
    latest_spec = DatasetSpec(
        label="latest_2025_26",
        season_end=2026,
        output_name="latest_2025_26_player_stats",
        source_url=NBASTUFFER_LATEST_URL,
    )

    original_raw = load_or_download_raw(original_spec)
    latest_raw = load_or_download_raw(
        latest_spec,
        use_zenodo_fallback=args.use_zenodo_fallback,
        refresh=args.refresh_data,
    )

    original_clean, original_quality = clean_dataset(original_raw, original_spec.label)
    latest_clean, latest_quality = clean_dataset(latest_raw, latest_spec.label)
    original_featured = add_features(original_clean)
    latest_featured = add_features(latest_clean)

    original_featured.to_csv(PROCESSED_DIR / "clean_featured_original_2022_23.csv", index=False)
    latest_featured.to_csv(PROCESSED_DIR / "clean_featured_latest_2025_26.csv", index=False)
    original_featured.to_csv(TABLE_DIR / "clean_featured_original_2022_23.csv", index=False)
    latest_featured.to_csv(TABLE_DIR / "clean_featured_latest_2025_26.csv", index=False)

    quality = pd.DataFrame([original_quality, latest_quality])
    quality.to_csv(TABLE_DIR / "data_quality_summary.csv", index=False)
    season_compare = compare_seasons(original_featured, latest_featured)
    season_compare.to_csv(TABLE_DIR / "season_comparison.csv", index=False)
    feature_dictionary = write_feature_dictionary()

    # Stage A: Reference Replication.
    # Reproduce the 07NBA-style workflow on the original 2022-23 dataset first.
    plot_missing_values(original_raw, prefix="original_", dataset_name="Original 2022-23")
    plot_position_distribution(original_featured, prefix="original_", dataset_name="Original 2022-23")
    plot_target_distribution(original_featured, prefix="original_", dataset_name="Original 2022-23")
    run_reference_replication_outputs(original_featured)
    original_reg_metrics = run_regression(original_featured, prefix="original_")
    original_reg_metrics.to_csv(TABLE_DIR / "original_regression_metrics.csv", index=False)
    original_clustered, original_cluster_profiles, original_silhouette = run_kmeans(
        original_featured,
        prefix="original_",
    )
    original_clustered.to_csv(TABLE_DIR / "original_players_with_clusters.csv", index=False)
    original_cluster_profiles.to_csv(TABLE_DIR / "original_cluster_profiles.csv", index=False)
    original_silhouette.to_csv(TABLE_DIR / "original_kmeans_silhouette.csv", index=False)

    # Stage B: Latest Season Redo and Extension.
    # Keep latest filenames stable for existing report/PPT/validation references.
    plot_missing_values(latest_raw)
    plot_position_distribution(latest_featured)
    plot_target_distribution(latest_featured)

    # regression -> continuous scoring prediction:
    # classification -> broad position group recognition:
    # clustering -> player style grouping:
    reg_metrics = run_regression(latest_featured)
    reg_metrics.to_csv(TABLE_DIR / "regression_metrics.csv", index=False)
    class_metrics, _, scored = run_classification(latest_featured)
    class_metrics.to_csv(TABLE_DIR / "model_metrics.csv", index=False)
    clustered, cluster_profiles, silhouette = run_kmeans(latest_featured)
    clustered.to_csv(TABLE_DIR / "players_with_clusters.csv", index=False)
    cluster_profiles.to_csv(TABLE_DIR / "cluster_profiles.csv", index=False)
    silhouette.to_csv(TABLE_DIR / "kmeans_silhouette.csv", index=False)

    top = top_players_table(scored, clustered)
    top.to_csv(TABLE_DIR / "top_players.csv", index=False)
    plot_top_players(top)

    # Stage C: Cross-season Prediction Validation.
    # Train on 2022-23 patterns, then compare predictions with actual 2025-26 outcomes.
    prediction_summary = run_cross_season_prediction(original_featured, latest_featured)

    write_summary(
        quality,
        season_compare,
        class_metrics,
        original_reg_metrics,
        reg_metrics,
        top,
        original_cluster_profiles,
        original_silhouette,
        cluster_profiles,
        silhouette,
        feature_dictionary,
        prediction_summary,
    )

    print("NBA project pipeline completed.")
    print(f"Tables: {TABLE_DIR}")
    print(f"Figures: {FIG_DIR}")
    print(f"Report summary: {REPORT_DIR / 'nba_project_summary.md'}")
    print("\nClassification metrics:")
    print(class_metrics.to_string(index=False))
    print("\nRegression metrics:")
    print(reg_metrics.to_string(index=False))
    print("\nTop players:")
    print(top.head(10).to_string(index=False))


# Purpose: Define pipeline command-line options.
# Input: user CLI flags.
# Output: argparse Namespace for run_pipeline.
def parse_args() -> argparse.Namespace:
    # --use-zenodo-fallback:
    # --refresh-data:
    parser = argparse.ArgumentParser(description="Run DS3003 NBA player data analysis pipeline.")
    parser.add_argument(
        "--use-zenodo-fallback",
        action="store_true",
        default=True,
        help="Use Zenodo 2025-26 CSV if Basketball Reference scraping fails for latest data.",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-download latest raw data instead of using cached CSV files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
