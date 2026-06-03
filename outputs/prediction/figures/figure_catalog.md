# Cross-season Prediction Figure Catalog

These figures test whether patterns learned from the 2022-23 player table transfer to the actual 2025-26 player table. They support prediction validation, not a claim of perfect future forecasting.

| file | analytical question | interpretation boundary |
|---|---|---|
| 01_actual_vs_predicted_ppg.png | How close are predicted and actual 2025-26 PPG values? | This validates scoring transfer on available latest-season data, not live future prediction. |
| 02_ppg_error_distribution.png | Are PPG errors centered near zero or systematically biased? | Error spread can reflect roster role changes and source differences. |
| 03_actual_vs_predicted_score.png | Can historical patterns transfer to the engineered best_player_score? | The score is project-defined, not an official NBA value label. |
| 04_top10_overlap.png | Do predicted top players overlap with actual top players? | Top-10 overlap is stricter than average error and can be low even when rank correlation is useful. |
| 05_rank_correlation.png | Does the predicted ordering resemble the actual ordering? | Spearman correlation evaluates ranking order, not exact value accuracy. |
| 06_position_confusion_matrix.png | Can a classifier trained on 2022-23 recognize 2025-26 position groups? | Position transfer measures statistical role signals, not player quality. |
