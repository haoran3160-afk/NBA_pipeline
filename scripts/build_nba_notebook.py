from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = ROOT / "src" / "nba_project_pipeline.py"
NOTEBOOK_PATH = ROOT / "code_NBAproject.ipynb"


ROOT_PATCH = """# Project paths and data source URLs.
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    _cwd = Path.cwd().resolve()
    for _candidate in [_cwd, *_cwd.parents]:
        if (_candidate / "src" / "nba_project_pipeline.py").exists():
            ROOT = _candidate
            break
    else:
        raise RuntimeError("Run this notebook from inside the nba_project folder.")
"""


SECTION_MARKDOWN = {
    "DatasetSpec": "## 3. Experimental Environment and Project Configuration\n\nThis section imports the Python libraries, defines the project folders, and stores metadata for the original and latest NBA datasets.",
    "get_with_retries": "## 4. Data Source Loading and Reproducibility\n\nThe project uses cached raw CSV files by default and only attempts online refresh when explicitly requested. This keeps the notebook reproducible for course submission.",
    "standardize_columns": "## 5. Data Standardization and Cleaning\n\nDifferent NBA data sources use different column names and formats. The cleaning stage converts them into one player-level schema before modeling.",
    "safe_div": "## 6. Feature Engineering\n\nBasketball concepts such as scoring rate, efficiency, ball handling, and defensive contribution are translated into numeric features that models can use.",
    "classification_features": "## 7. Modeling Feature Sets\n\nThe regression, classification, and clustering tasks use controlled feature lists so target labels and ranking variables do not leak into the model inputs.",
    "run_classification": "## 8. Stage B: 2025-26 Latest-Season Redo - Position-Group Classification\n\nThe classification task predicts `position_group` from numeric box-score profiles. It does not predict `elite_player`, so it avoids the circular target problem.",
    "run_regression": "## 9. Scoring Regression\n\nRegression models estimate continuous scoring output and test whether player statistics contain a learnable scoring signal.",
    "run_kmeans": "## 10. KMeans Player-Style Clustering\n\nKMeans is used as an unsupervised style-discovery method. It explains player types and does not produce prediction accuracy.",
    "write_feature_dictionary": "## 11. Best-Player Ranking and Season Comparison\n\nThe transparent `best_player_score` ranks players using scoring, rebounding, assists, defense, efficiency, playing time, and turnover penalty.",
    "plot_missing_values": "## 12. Latest-Season Visualization Functions\n\nThese functions generate single-purpose figures for data quality, target distribution, model metrics, clustering, and best-player ranking.",
    "normalize_percent_scale": "## 13. Cross-season Prediction Validation\n\nThis stage trains on 2022-23 data, predicts actual 2025-26 outcomes, and compares predicted values with observed latest-season statistics.",
    "run_reference_replication_outputs": "## 14. Stage A: 2022-23 Reference Workflow Replication\n\nThe reference workflow reproduces the original NBA-style descriptive analysis, leaderboards, relationship plots, clustering-style visuals, and prediction check.",
    "write_summary": "## 15. Report Summary and Pipeline Orchestration\n\nThe final orchestration cell runs Stage A replication, Stage B latest-season modeling, and Stage C cross-season validation.",
}


INTRO_CELLS = [
    (
        "markdown",
        """# NBA Player Data Analysis\n\nThis notebook is the executable version of the NBA Data Processing Workshop project. It follows a course-report structure: data preparation, feature engineering, modeling, visual evidence, discussion, and conclusion.\n\nThe notebook keeps the Python pipeline logic intact while adapting path handling for Jupyter execution.""",
    ),
    (
        "markdown",
        """## 1. Abstract\n\nThe project has three stages. Stage A reproduces the 2022-23 reference NBA workflow. Stage B uses latest 2025-26 NBA player data to run regression, position-group classification, KMeans clustering, and transparent best-player ranking. Stage C validates transferability by training on 2022-23 data and comparing predictions with actual 2025-26 outcomes.""",
    ),
    (
        "markdown",
        """## 2. Interpretation Boundaries\n\n- `elite_player` is an engineered ranking label, not an official NBA award label.\n- Classification predicts `position_group`, not player quality.\n- KMeans explains player style groups; it is not an accuracy model.\n- `best_player_score` is a transparent weighted score for this course project, not an official NBA metric.\n- Cross-season validation compares predictions with actual 2025-26 data and does not claim perfect future prediction.""",
    ),
]


RUN_AND_DISPLAY_CELLS = [
    (
        "markdown",
        """## 16. Run the Complete NBA Pipeline\n\nThe notebook uses cached raw CSV files by default. This avoids depending on live web downloads during classroom execution.""",
    ),
    (
        "code",
        """# ------------------------------------------------------------
# RUN COMPLETE PIPELINE
# Executes Stage A replication, Stage B latest-season modeling,
# and Stage C cross-season prediction validation.
# ------------------------------------------------------------
args = argparse.Namespace(use_zenodo_fallback=True, refresh_data=False)
run_pipeline(args)
""",
    ),
    (
        "markdown",
        """## 17. Core Output Tables\n\nThe following tables summarize the main modeling results and best-player outputs generated by the pipeline.""",
    ),
    (
        "code",
        """# ------------------------------------------------------------
# DISPLAY CORE RESULT TABLES
# Shows the main outputs used in the written report and presentation.
# ------------------------------------------------------------
from IPython.display import display

tables_to_show = {
    "Classification metrics": TABLE_DIR / "model_metrics.csv",
    "Regression metrics": TABLE_DIR / "regression_metrics.csv",
    "Top players": TABLE_DIR / "top_players.csv",
    "Cluster profiles": TABLE_DIR / "cluster_profiles.csv",
    "Cross-season PPG metrics": PREDICTION_TABLE_DIR / "cross_season_regression_metrics.csv",
    "Cross-season score metrics": PREDICTION_TABLE_DIR / "cross_season_score_metrics.csv",
    "Cross-season position metrics": PREDICTION_TABLE_DIR / "cross_season_classification_metrics.csv",
}

for title, path in tables_to_show.items():
    print(f"\\n{title}: {path}")
    df = pd.read_csv(path)
    display(df.head(15))
""",
    ),
    (
        "markdown",
        """## 18. Core Visual Evidence\n\nThe figures below provide visual evidence for Stage A replication, Stage B modeling, best-player ranking, and cross-season validation.""",
    ),
    (
        "code",
        """# ------------------------------------------------------------
# DISPLAY SELECTED OUTPUT FIGURES
# These are the figures most directly tied to course requirements.
# ------------------------------------------------------------
from IPython.display import Image, display

figures_to_show = [
    FIG_DIR / "original_reference_07_top_10_scorers.png",
    FIG_DIR / "original_reference_16_correlation_heatmap.png",
    FIG_DIR / "fig_regression_model_comparison.png",
    FIG_DIR / "fig_classification_model_comparison.png",
    FIG_DIR / "fig_logistic_confusion_matrix.png",
    FIG_DIR / "fig_kmeans_pca.png",
    FIG_DIR / "fig_cluster_profile_heatmap.png",
    FIG_DIR / "fig_top_players.png",
    PREDICTION_FIG_DIR / "01_actual_vs_predicted_ppg.png",
    PREDICTION_FIG_DIR / "03_actual_vs_predicted_score.png",
    PREDICTION_FIG_DIR / "06_position_confusion_matrix.png",
]

for fig_path in figures_to_show:
    print(fig_path)
    display(Image(filename=str(fig_path), width=760))
""",
    ),
    (
        "markdown",
        """## 19. Discussion\n\nThe strongest evidence is not a single ranking table. It is the full chain from reproducible data loading, player-level cleaning, basketball feature engineering, supervised modeling, unsupervised style segmentation, weighted ranking, and cross-season validation. The classification task is intentionally separated from the best-player score, which makes the project methodologically cleaner.""",
    ),
    (
        "markdown",
        """## 20. Limitations and Conclusion\n\nThe project uses box-score statistics, so it cannot fully capture injuries, lineup context, opponent strength, salary value, or play-by-play impact. Even so, the workflow satisfies the course requirement by reproducing the original NBA analysis, redoing the analysis with latest-season data, applying regression/classification/clustering, outputting best players, and producing interpretable findings backed by tables and figures.""",
    ),
]


def source_lines() -> list[str]:
    text = PIPELINE_PATH.read_text(encoding="utf-8")
    text = text.replace("# Project paths and data source URLs.\nROOT = Path(__file__).resolve().parents[1]\n", ROOT_PATCH)
    return text.splitlines(keepends=True)


def node_start_line(node: ast.AST) -> int:
    decorator_lines = [d.lineno for d in getattr(node, "decorator_list", [])]
    return min([getattr(node, "lineno", 1), *decorator_lines])


def top_level_chunks(lines: list[str]) -> list[tuple[str, str]]:
    module = ast.parse("".join(lines))
    nodes = [
        node
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    ]
    chunks: list[tuple[str, str]] = []
    if not nodes:
        return [("module", "".join(lines))]

    first_start = node_start_line(nodes[0]) - 1
    chunks.append(("module_setup", "".join(lines[:first_start])))

    previous_end = first_start
    for index, node in enumerate(nodes):
        raw_start = node_start_line(node) - 1
        start = raw_start
        while start > previous_end and (
            lines[start - 1].strip() == "" or lines[start - 1].lstrip().startswith("#")
        ):
            start -= 1
        next_start = len(lines)
        if index + 1 < len(nodes):
            next_node = nodes[index + 1]
            next_start = node_start_line(next_node) - 1
        chunk = "".join(lines[start:next_start]).rstrip() + "\n"
        chunks.append((getattr(node, "name", f"chunk_{index}"), chunk))
        previous_end = next_start
    return chunks


def cell(cell_type: str, source: str) -> dict:
    payload = {
        "cell_type": cell_type,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if cell_type == "code":
        payload["execution_count"] = None
        payload["outputs"] = []
    return payload


def build_notebook() -> dict:
    cells: list[dict] = [cell(kind, text) for kind, text in INTRO_CELLS]
    for name, code in top_level_chunks(source_lines()):
        if name in SECTION_MARKDOWN:
            cells.append(cell("markdown", SECTION_MARKDOWN[name]))
        if name == "module_setup":
            cells.append(cell("code", code))
        elif name not in {"parse_args"}:
            cells.append(cell("code", code))
    cells.extend(cell(kind, text) for kind, text in RUN_AND_DISPLAY_CELLS)
    for index, notebook_cell in enumerate(cells, start=1):
        notebook_cell["id"] = f"nba-{index:03d}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "nba_project_venv",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = build_notebook()
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"Wrote {NOTEBOOK_PATH}")
    print(f"Cells: {len(notebook['cells'])}")


if __name__ == "__main__":
    main()
