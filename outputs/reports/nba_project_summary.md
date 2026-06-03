# NBA Player Data Analysis Summary

## Server decision

No server is required. The workflow uses local CSV files, Pandas, scikit-learn, and static figures. This reproduces the analytical workflow locally because the NBA player table is small; it does not claim to exactly reproduce a Spark/Hadoop runtime environment.

## Course requirement mapping

The project first reproduces the analytical workflow of the 07NBA document on the original 2022-23 dataset, including preprocessing, visualization, regression, and KMeans clustering.

The project then reruns and extends the workflow on the latest 2025-26 dataset, adding position_group classification and best-player ranking.

## Data sources

| dataset          |   raw_rows |   rows_after_player_dedup |   rows_after_validity_filter |   numeric_missing_values_filled |   unique_players | source_url                                                                                      |
|:-----------------|-----------:|--------------------------:|-----------------------------:|--------------------------------:|-----------------:|:------------------------------------------------------------------------------------------------|
| original_2022_23 |        539 |                       539 |                          539 |                               0 |              539 | https://www.kaggle.com/api/v1/datasets/download/amirhosseinmirzaie/nba-players-stats2023-season |
| latest_2025_26   |        661 |                       582 |                          582 |                            1164 |              582 | https://www.nbastuffer.com/2025-2026-nba-player-stats/                                          |

## Data and preprocessing results

| dataset          |   players |   avg_age |   avg_ppg |   median_ppg |   avg_rpg |   avg_apg |   elite_threshold |
|:-----------------|----------:|----------:|----------:|-------------:|----------:|----------:|------------------:|
| original_2022_23 |       539 |    25.97  |     9.119 |        7.033 |     3.541 |     2.068 |             0.311 |
| latest_2025_26   |       582 |    26.564 |     9.143 |        7.9   |     3.571 |     2.145 |             0.334 |

Cleaning steps used in the reproducible script:

- standardized column names from Kaggle, Basketball Reference, Zenodo, or NBAstuffer style tables;
- deduplicated traded players by keeping total rows when available;
- filled numeric missing values with medians;
- removed invalid player rows such as non-positive games or impossible ages;
- built per-game, per-minute, efficiency, playmaking, and composite best-player features.

## Reference replication: 2022-23 original dataset

Stage A uses the original 2022-23 dataset to reproduce the reference workflow before any latest-season extension. Outputs are written with an `original_` prefix so they remain separate from the latest-season redo.

Original replication regression:

| model                   |      mae |    rmse |       r2 |
|:------------------------|---------:|--------:|---------:|
| Random Forest Regressor |  88.1423 | 132.795 | 0.925422 |
| Ridge Regression        | 113.564  | 152.765 | 0.901306 |
| Linear Regression       | 114.631  | 153.579 | 0.900252 |

Best original replication regression model by RMSE: **Random Forest Regressor**.

Original replication KMeans: technical best K by silhouette score is **2**. The report table uses **K=4** when available for role-level interpretation.

|   cluster |    ppg |   rpg |   apg |   spg |   bpg |   tov_pg |   pts_per_min |   assist_turnover_ratio |   shooting_efficiency |   three_point_rate |   count | cluster_role                     |
|----------:|-------:|------:|------:|------:|------:|---------:|--------------:|------------------------:|----------------------:|-------------------:|--------:|:---------------------------------|
|         0 | 12.239 | 3.923 | 3.226 | 0.969 | 0.378 |    1.457 |         0.444 |                   2.218 |                45.342 |              0.425 |     108 | Balanced rotation players        |
|         1 |  5.292 | 2.231 | 1.139 | 0.427 | 0.216 |    0.629 |         0.357 |                   1.825 |                42.735 |              0.494 |     212 | Role or low-usage players        |
|         2 |  8.374 | 5.669 | 1.119 | 0.482 | 0.83  |    1.015 |         0.422 |                   1.08  |                58.74  |              0.132 |      88 | Interior rebound/defense players |
|         3 | 23.408 | 6.25  | 5.517 | 1.036 | 0.519 |    2.773 |         0.684 |                   1.998 |                48.366 |              0.329 |      62 | Star scorers and creators        |

## Latest season redo: 2025-26 dataset

Stage B reruns the same preprocessing, visualization, regression, and KMeans workflow on the latest dataset, then adds the classification and best-player ranking extension.

## Regression

Target: points per game (`pts`). Features exclude direct `pts` derivatives where possible and use minutes, games, efficiency, rebounds, assists, defense, turnover, and role indicators.

| model                   |     mae |    rmse |       r2 |
|:------------------------|--------:|--------:|---------:|
| Ridge Regression        | 1.71722 | 2.36658 | 0.856837 |
| Linear Regression       | 1.72038 | 2.37059 | 0.856351 |
| Random Forest Regressor | 1.92078 | 2.74545 | 0.807329 |

Best latest-season regression model by RMSE: **Ridge Regression**.

## Classification

Latest only. Target: `position_group`, derived from raw player position labels with a deterministic C > F > G priority rule. Logistic Regression is the main interpretable model; Random Forest and MLP are comparison models.

| model               |   accuracy |   precision_weighted |   recall_weighted |   f1_weighted |
|:--------------------|-----------:|---------------------:|------------------:|--------------:|
| MLP                 |   0.774194 |             0.779451 |          0.774194 |      0.775162 |
| Logistic Regression |   0.774194 |             0.773105 |          0.774194 |      0.773183 |
| Random Forest       |   0.75     |             0.75449  |          0.75     |      0.750679 |

Best classification model by weighted F1: **MLP**. The report should discuss accuracy, weighted precision, weighted recall, weighted F1, and the confusion matrix rather than accuracy alone.

Interpretation guardrail: classification now predicts `position_group`, not `elite_player`. This avoids the earlier circular-logic issue where `elite_player` was derived from `best_player_score` and then predicted from overlapping performance features. High classification performance means box-score profiles contain positional signals; it does not mean the model evaluates overall player quality. `elite_player` remains an engineered ranking label only.

## Feature dictionary

| feature               | meaning                                                            | usage                                     |
|:----------------------|:-------------------------------------------------------------------|:------------------------------------------|
| ppg                   | Points per game                                                    | score, classification, clustering         |
| rpg                   | Rebounds per game                                                  | score, classification, clustering         |
| apg                   | Assists per game                                                   | score, classification, clustering         |
| spg                   | Steals per game                                                    | score, classification, clustering         |
| bpg                   | Blocks per game                                                    | score, classification, clustering         |
| tov_pg                | Turnovers per game                                                 | score penalty, classification, clustering |
| pts_per_min           | Scoring efficiency by playing time                                 | score, classification, clustering         |
| assist_turnover_ratio | Playmaking control proxy                                           | classification, clustering                |
| shooting_efficiency   | Effective or field-goal shooting efficiency                        | score, classification, clustering         |
| three_point_rate      | Three-point attempts per game or share of attempts                 | classification, clustering                |
| position_group        | Broad position label derived from raw pos using C > F > G priority | classification target                     |
| best_player_score     | Transparent weighted composite score for ranking                   | ranking only                              |
| elite_player          | Top 25 percent by best_player_score                                | ranking label only                        |

## KMeans clustering

Technical best K by silhouette score: **2**. Report/PPT cluster table uses **K=4** because four groups produce more useful basketball roles while preserving the silhouette comparison in `kmeans_silhouette.csv`.

|   cluster |    ppg |   rpg |   apg |   spg |   bpg |   tov_pg |   pts_per_min |   assist_turnover_ratio |   shooting_efficiency |   three_point_rate |   count | cluster_role                     |
|----------:|-------:|------:|------:|------:|------:|---------:|--------------:|------------------------:|----------------------:|-------------------:|--------:|:---------------------------------|
|         0 |  4.335 | 2.137 | 0.973 | 0.418 | 0.215 |    0.545 |         0.344 |                   0.614 |                 0.521 |              1.793 |     170 | Role or low-usage players        |
|         1 | 10.938 | 6.821 | 1.707 | 0.733 | 1.068 |    1.256 |         0.449 |                   0.746 |                 0.601 |              1.803 |      72 | Interior rebound/defense players |
|         2 | 20.619 | 5.624 | 5.38  | 1.17  | 0.458 |    2.532 |         0.649 |                   1.521 |                 0.538 |              5.641 |      80 | Star scorers and creators        |
|         3 | 10.531 | 3.512 | 2.635 | 0.864 | 0.328 |    1.299 |         0.442 |                   1.139 |                 0.535 |              4.195 |     173 | Perimeter scoring role players   |

Cluster roles are heuristic labels for presentation. They should be explained using the cluster profile table and PCA scatter figure.

## Best players

The top five players by transparent composite `best_player_score` are: **Nikola Jokic, Luka Doncic, Victor Wembanyama, Shai Gilgeous-Alexander, Giannis Antetokounmpo**. Best players are ranked by `best_player_score`, not by classification probability.

| player                  | team   | pos   | position_group   |   age |   games |   minutes |   pts |   reb |   ast |   best_player_score |   elite_player |   cluster |
|:------------------------|:-------|:------|:-----------------|------:|--------:|----------:|------:|------:|------:|--------------------:|---------------:|----------:|
| Nikola Jokic            | Den    | C     | Center           |  31.1 |      65 |      34.8 |  27.7 |  12.9 |  10.7 |              0.6802 |              1 |         2 |
| Luka Doncic             | Lal    | F-G   | Forward          |  27.1 |      64 |      35.8 |  33.5 |   7.7 |   8.3 |              0.6362 |              1 |         2 |
| Victor Wembanyama       | San    | F-C   | Center           |  22.3 |      64 |      29.2 |  25   |  11.5 |   3.1 |              0.6258 |              1 |         1 |
| Shai Gilgeous-Alexander | Okc    | G     | Guard            |  27.8 |      68 |      33.2 |  31.1 |   4.3 |   6.6 |              0.6025 |              1 |         2 |
| Giannis Antetokounmpo   | Mil    | F     | Forward          |  31.4 |      36 |      28.9 |  27.6 |   9.8 |   5.4 |              0.5776 |              1 |         2 |
| Tyrese Maxey            | Phi    | G     | Guard            |  25.4 |      70 |      38   |  28.3 |   4.1 |   6.6 |              0.5627 |              1 |         2 |
| Kawhi Leonard           | Lac    | F     | Forward          |  34.8 |      65 |      32.1 |  27.9 |   6.4 |   3.6 |              0.5574 |              1 |         2 |
| Cade Cunningham         | Det    | G     | Guard            |  24.5 |      64 |      33.9 |  23.9 |   5.5 |   9.9 |              0.5284 |              1 |         2 |
| Jalen Johnson           | Atl    | F     | Forward          |  24.3 |      72 |      35.2 |  22.5 |  10.3 |   7.9 |              0.5268 |              1 |         2 |
| Donovan Mitchell        | Cle    | G     | Guard            |  29.6 |      70 |      33.5 |  27.9 |   4.5 |   5.7 |              0.522  |              1 |         2 |

## Cross-season prediction validation

Stage C cross-season prediction validation trains models on the original 2022-23 featured data and tests them against the actual 2025-26 featured data. This section improves credibility by testing whether patterns learned from historical data transfer to the latest season. It does not claim perfect future prediction.

| task                    | best_model          | primary_metric   |   primary_value | secondary_metric   |   secondary_value |   top10_overlap_rate | interpretation                                                                                                                           |
|:------------------------|:--------------------|:-----------------|----------------:|:-------------------|------------------:|---------------------:|:-----------------------------------------------------------------------------------------------------------------------------------------|
| ppg_prediction          | Ridge Regression    | rmse             |      2.53541    | spearman_rank_corr |          0.941354 |                  0.3 | Historical scoring patterns are evaluated against actual 2025-26 PPG; lower RMSE and higher rank correlation indicate stronger transfer. |
| score_prediction        | Ridge Regression    | rmse             |      0.00743012 | spearman_rank_corr |          0.999786 |                  0.9 | This validates transfer of the project-defined best_player_score, not an official NBA quality label.                                     |
| position_group_transfer | Logistic Regression | f1_weighted      |      0.743815   | accuracy           |          0.745455 |                nan   | Cross-season classification measures whether box-score profiles preserve positional signals from 2022-23 to 2025-26.                     |

PPG transfer best model: **Ridge Regression** with rmse = **2.535** and Spearman rank correlation = **0.941**.

Composite-score transfer best model: **Ridge Regression** with rmse = **0.007** and Spearman rank correlation = **1.000**. This validates the project-defined `best_player_score`, not an official NBA player-quality label.

Position-group transfer best model: **Logistic Regression** with weighted F1 = **0.744** and accuracy = **0.745**. Classification accuracy here means broad position recognition, not player-quality evaluation.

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
