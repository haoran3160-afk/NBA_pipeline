from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
REPORTS = ROOT / "outputs" / "reports"
PREDICTION_TABLES = ROOT / "outputs" / "prediction" / "tables"
PREDICTION_FIGURES = ROOT / "outputs" / "prediction" / "figures"


# Purpose: Assert that one required project artifact exists and is not empty.
# Input: path to a generated table, figure, raw file, or report artifact.
# Output: raises AssertionError on failure, otherwise returns None.
def require_file(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty output: {path}")


# Purpose: Run the full project-output validation checklist.
# Input: generated files under data/raw, outputs/tables, outputs/figures, and outputs/reports.
# Output: prints a pass message or raises AssertionError with the missing requirement.
def main() -> None:
    required_tables = [
        "clean_featured_original_2022_23.csv",
        "clean_featured_latest_2025_26.csv",
        "original_regression_metrics.csv",
        "original_players_with_clusters.csv",
        "original_cluster_profiles.csv",
        "original_kmeans_silhouette.csv",
        "original_reference_team_stats.csv",
        "original_reference_dataset_info.csv",
        "original_reference_dataset_head.csv",
        "original_reference_pos_counts.csv",
        "original_reference_cleaned_data.csv",
        "original_reference_processed_data.csv",
        "original_reference_pos_stats.csv",
        "original_reference_age_stats.csv",
        "original_reference_team_top_scorers.csv",
        "original_reference_pos_top_scorers.csv",
        "original_reference_age_top_scorers.csv",
        "original_reference_top_10_scorers.csv",
        "original_reference_player_avg_rebounds.csv",
        "original_reference_player_avg_assists.csv",
        "original_reference_player_pts_per_min.csv",
        "original_reference_player_shooting.csv",
        "original_reference_team_win_lose_rate.csv",
        "original_reference_linear_relationship_metrics.csv",
        "original_reference_prediction_metrics.csv",
        "original_reference_specific_player_prediction.csv",
        "original_reference_correlation_matrix.csv",
        "original_reference_style_clusters.csv",
        "original_reference_shooting_clusters.csv",
        "original_reference_pdf_code_coverage.csv",
        "model_metrics.csv",
        "regression_metrics.csv",
        "top_players.csv",
        "cluster_profiles.csv",
        "feature_dictionary.csv",
        "kmeans_silhouette.csv",
        "data_quality_summary.csv",
    ]
    for name in required_tables:
        require_file(TABLES / name)

    prediction_tables = [
        "cross_season_ppg_predictions.csv",
        "cross_season_regression_metrics.csv",
        "cross_season_score_predictions.csv",
        "cross_season_score_metrics.csv",
        "cross_season_position_predictions.csv",
        "cross_season_classification_metrics.csv",
        "cross_season_prediction_summary.csv",
    ]
    for name in prediction_tables:
        require_file(PREDICTION_TABLES / name)

    for name in [
        "original_fig_missing_values.png",
        "original_fig_position_distribution.png",
        "original_fig_target_distribution.png",
        "original_fig_regression_model_comparison.png",
        "original_fig_kmeans_pca.png",
        "original_fig_cluster_profile_heatmap.png",
        "original_reference_01_team_stats_distribution.png",
        "original_reference_02_pos_stats_bar.png",
        "original_reference_02_pos_stats_echarts.html",
        "original_reference_hdfs_command_equivalents.txt",
        "original_reference_03_age_stats_bar.png",
        "original_reference_04_team_top_scorers.png",
        "original_reference_05_pos_top_scorers.png",
        "original_reference_06_age_top_scorers.png",
        "original_reference_07_top_10_scorers.png",
        "original_reference_08_rebounds_distribution.png",
        "original_reference_09_assists_distribution.png",
        "original_reference_10_pts_per_min_distribution.png",
        "original_reference_11_team_win_lose_rate.png",
        "original_reference_12_kmeans_points_rebounds.png",
        "original_reference_13_kmeans_points_assists.png",
        "original_reference_14_kmeans_fg_3p.png",
        "original_reference_15_linear_relationships.png",
        "original_reference_16_correlation_heatmap.png",
        "original_reference_17_actual_vs_predicted_points.png",
        "fig_missing_values_latest.png",
        "fig_position_distribution_latest.png",
        "fig_target_distribution_latest.png",
        "fig_classification_model_comparison.png",
        "fig_logistic_confusion_matrix.png",
        "fig_kmeans_pca.png",
    ]:
        require_file(FIGURES / name)

    for name in [
        "01_actual_vs_predicted_ppg.png",
        "02_ppg_error_distribution.png",
        "03_actual_vs_predicted_score.png",
        "04_top10_overlap.png",
        "05_rank_correlation.png",
        "06_position_confusion_matrix.png",
        "figure_catalog.md",
    ]:
        require_file(PREDICTION_FIGURES / name)

    require_file(REPORTS / "nba_project_summary.md")

    model_metrics = pd.read_csv(TABLES / "model_metrics.csv")
    needed = {"model", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted"}
    if not needed.issubset(model_metrics.columns):
        raise AssertionError(f"model_metrics.csv missing columns: {needed - set(model_metrics.columns)}")
    if len(model_metrics) < 3:
        raise AssertionError("Expected at least Logistic Regression, Random Forest, and MLP metrics")

    top_players = pd.read_csv(TABLES / "top_players.csv")
    if len(top_players) < 10:
        raise AssertionError("Expected at least 10 top players")
    if not {"player", "best_player_score"}.issubset(top_players.columns):
        raise AssertionError("top_players.csv missing key scoring columns")

    clusters = pd.read_csv(TABLES / "cluster_profiles.csv")
    if clusters["cluster"].nunique() < 4:
        raise AssertionError("Expected four report-ready KMeans clusters")
    if "cluster_role" not in clusters.columns:
        raise AssertionError("cluster_profiles.csv must include presentation-ready cluster_role labels")

    features = pd.read_csv(TABLES / "feature_dictionary.csv")
    if not {"feature", "meaning", "usage"}.issubset(features.columns):
        raise AssertionError("feature_dictionary.csv missing required columns")

    clean_latest = pd.read_csv(TABLES / "clean_featured_latest_2025_26.csv")
    if "position_group" not in clean_latest.columns:
        raise AssertionError("clean_featured_latest_2025_26.csv must include position_group")
    expected_groups = {"Guard", "Forward", "Center"}
    observed_groups = set(clean_latest["position_group"].dropna().unique())
    if not expected_groups.issubset(observed_groups):
        raise AssertionError(f"position_group missing expected classes: {expected_groups - observed_groups}")
    if clean_latest["three_point_rate"].max() > 15:
        raise AssertionError("three_point_rate has implausible values; check mixed total/per-game source semantics")

    prediction_reg = pd.read_csv(PREDICTION_TABLES / "cross_season_regression_metrics.csv")
    needed = {
        "task",
        "model",
        "mae",
        "rmse",
        "r2",
        "spearman_rank_corr",
        "top10_overlap_count",
        "top10_overlap_rate",
        "n_train",
        "n_test",
        "feature_count",
    }
    if not needed.issubset(prediction_reg.columns):
        raise AssertionError(f"cross_season_regression_metrics.csv missing columns: {needed - set(prediction_reg.columns)}")

    prediction_score = pd.read_csv(PREDICTION_TABLES / "cross_season_score_metrics.csv")
    needed = {
        "task",
        "model",
        "mae",
        "rmse",
        "spearman_rank_corr",
        "top10_overlap_count",
        "top10_overlap_rate",
        "n_train",
        "n_test",
        "feature_count",
    }
    if not needed.issubset(prediction_score.columns):
        raise AssertionError(f"cross_season_score_metrics.csv missing columns: {needed - set(prediction_score.columns)}")

    prediction_class = pd.read_csv(PREDICTION_TABLES / "cross_season_classification_metrics.csv")
    needed = {
        "task",
        "model",
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "n_train",
        "n_test",
        "feature_count",
    }
    if not needed.issubset(prediction_class.columns):
        raise AssertionError(f"cross_season_classification_metrics.csv missing columns: {needed - set(prediction_class.columns)}")
    if "Logistic Regression" not in set(prediction_class["model"]):
        raise AssertionError("Cross-season classification must include Logistic Regression")

    prediction_summary = pd.read_csv(PREDICTION_TABLES / "cross_season_prediction_summary.csv")
    expected_tasks = {"ppg_prediction", "score_prediction", "position_group_transfer"}
    if not expected_tasks.issubset(set(prediction_summary["task"])):
        raise AssertionError(f"cross-season prediction summary missing tasks: {expected_tasks - set(prediction_summary['task'])}")

    for raw_name in ["original_2022_23_kaggle.csv", "latest_2025_26_player_stats.csv"]:
        raw_path = ROOT / "data" / "raw" / raw_name
        require_file(raw_path)
        prefix = raw_path.read_text(encoding="utf-8", errors="ignore")[:100].lower()
        if "<html" in prefix:
            raise AssertionError(f"Raw data cache is an HTML page, not CSV: {raw_path}")

    summary = (REPORTS / "nba_project_summary.md").read_text(encoding="utf-8")
    for phrase in [
        "Course requirement mapping",
        "Reference replication: 2022-23 original dataset",
        "Latest season redo: 2025-26 dataset",
        "The project first reproduces the analytical workflow",
        "The project then reruns and extends the workflow",
        "Interpretation guardrail",
        "position_group",
        "circular-logic",
        "Cross-season prediction validation",
        "cross-season prediction",
        "2022-23",
        "2025-26",
        "does not claim perfect future prediction",
    ]:
        if phrase not in summary:
            raise AssertionError(f"Report summary must include: {phrase}")

    print("Validation passed: required tables, figures, and report summary exist.")


if __name__ == "__main__":
    main()
