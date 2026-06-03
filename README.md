# NBA Player Data Analysis Pipeline

This repository contains a Data Processing Workshop course project focused on NBA player statistics. The project builds a reproducible local data-processing pipeline that starts from raw season data, produces cleaned player-level datasets, runs multiple data-science models, and exports tables, figures, a notebook, and report-ready evidence.

The project is designed as a course submission and portfolio project. It emphasizes reproducibility, clear model boundaries, interpretable features, and evidence-based reporting rather than a web application or dashboard.

## Project Overview

The analysis follows a three-stage workflow.

1. **Stage A: 2022-23 reference workflow replication**
   - Reproduces the original NBA analysis direction using the 2022-23 player dataset.
   - Generates descriptive statistics, scoring leaderboards, distribution plots, correlation analysis, clustering-style visuals, and a prediction check.
   - Shows that the course reference workflow can be reproduced locally.

2. **Stage B: 2025-26 latest-season redo**
   - Repeats and extends the analysis with the latest-season NBA player dataset used in this project.
   - Performs data cleaning, feature engineering, regression, position-group classification, KMeans clustering, and best-player ranking.
   - Uses the latest dataset as the main analytical contribution.

3. **Stage C: cross-season prediction validation**
   - Trains models on 2022-23 data and evaluates them against actual 2025-26 player outcomes.
   - Compares predicted and actual PPG, predicted and actual composite score, and transferred position-group classification.
   - Tests whether historical statistical patterns transfer to the latest season without claiming perfect future prediction.

## Repository Structure

```text
.
├── code_NBAproject.ipynb          # Executable notebook version of the full workflow
├── data/
│   ├── raw/                       # Cached raw CSV files for reproducible runs
│   └── processed/                 # Cleaned and feature-engineered player tables
├── outputs/
│   ├── figures/                   # Stage A and Stage B core figures
│   ├── prediction/                # Cross-season validation tables and figures
│   ├── reports/                   # Markdown summaries and project walkthrough
│   ├── tables/                    # Model metrics, rankings, clusters, and data checks
│   └── final/                     # Final course report and selected presentation assets
├── scripts/
│   └── build_nba_notebook.py      # Regenerates the notebook from the Python pipeline
├── src/
│   └── nba_project_pipeline.py    # Main reproducible Python pipeline
├── tests/
│   └── validate_outputs.py        # Output validation checklist
├── requirements.txt
└── README.md
```

## Data Sources

The repository includes cached CSV files under `data/raw/` so the project can be rerun without relying on live web downloads.

- `original_2022_23_kaggle.csv`: original-season dataset used for reference workflow replication.
- `latest_2025_26_player_stats.csv`: latest-season player dataset used for the extended analysis.

The pipeline contains online fallback logic, but the default run uses local cached raw files. This is intentional because public sports-data websites can block scripted requests, timeout, or return challenge pages.

## Methodology

### Data Cleaning

The pipeline standardizes column names, converts numeric fields, handles missing values, removes duplicate player rows, filters invalid values, and creates a consistent player-level table for both seasons.

### Feature Engineering

Basketball concepts are converted into model-ready variables, including:

- points, rebounds, assists, steals, blocks, and turnovers per game
- points, rebounds, and assists per minute
- assist-to-turnover ratio
- shooting efficiency
- three-point rate
- starter rate
- win-rate proxy

The feature design keeps player names, teams, raw position labels, ranking labels, and target columns out of the model input features where they would create leakage.

### Regression

Regression models evaluate whether player statistics can explain continuous scoring output. The project uses linear models and tree-based comparison models, with metrics such as MAE, RMSE, and R2.

### Classification

The classification task predicts `position_group` from player statistical profiles.

The target classes are:

- `Guard`
- `Forward`
- `Center`

This task is intentionally separated from the best-player ranking. It does not predict `elite_player` and does not evaluate player quality. The goal is to test whether box-score behavior contains measurable positional signals.

### KMeans Clustering

KMeans is used for unsupervised player-style discovery. The clustering output is interpreted as player typology, such as creators, interior rebound/defense players, perimeter role players, and low-usage role players. KMeans is not treated as a prediction-accuracy model.

### Weighted Best-Player Score

The project ranks players with a transparent composite score named `best_player_score`. It combines scoring, rebounding, assists, defense-related statistics, efficiency, playing time, and turnover penalty.

This score is a project-specific ranking rule, not an official NBA metric or award label.

## Key Outputs

Core tables:

- `outputs/tables/model_metrics.csv`
- `outputs/tables/regression_metrics.csv`
- `outputs/tables/top_players.csv`
- `outputs/tables/cluster_profiles.csv`
- `outputs/tables/feature_dictionary.csv`
- `outputs/prediction/tables/cross_season_prediction_summary.csv`

Core figures:

- `outputs/figures/original_reference_*.png`
- `outputs/figures/fig_regression_model_comparison.png`
- `outputs/figures/fig_classification_model_comparison.png`
- `outputs/figures/fig_logistic_confusion_matrix.png`
- `outputs/figures/fig_kmeans_pca.png`
- `outputs/figures/fig_cluster_profile_heatmap.png`
- `outputs/figures/fig_top_players.png`
- `outputs/prediction/figures/*.png`

Final report:

- `outputs/final/report/GROUP_24_NBAproject.pdf`

## How to Run

Create and activate a Python environment, then install dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the full Python pipeline:

```powershell
.\.venv\Scripts\python.exe src\nba_project_pipeline.py
```

Validate generated outputs:

```powershell
.\.venv\Scripts\python.exe tests\validate_outputs.py
```

Regenerate the notebook:

```powershell
.\.venv\Scripts\python.exe scripts\build_nba_notebook.py
```

Execute the notebook from the command line:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute code_NBAproject.ipynb --output code_NBAproject_executed.ipynb --ExecutePreprocessor.timeout=1200
```

## Interpretation Boundaries

- `elite_player` is an engineered top-quartile ranking label, not official NBA ground truth.
- `position_group` classification tests role signals, not player quality.
- `best_player_score` is transparent and explainable, but it is still a project-defined scoring rule.
- Cross-season validation compares model predictions with actual 2025-26 data and does not claim perfect future prediction.
- Box-score data does not fully capture injuries, lineup context, opponent quality, salary value, or play-by-play impact.

## Technical Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- Jupyter Notebook

## Course Context

This project was developed for a Data Processing Workshop course. It demonstrates a complete data-processing and modeling workflow: data acquisition, cleaning, feature engineering, regression, classification, clustering, validation, visualization, and final reporting.
