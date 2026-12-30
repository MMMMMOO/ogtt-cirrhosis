# Analysis guide

## Estimation

The cohort is split by stratified five-fold cross-validation repeated ten times. Each subject contributes one held-out probability per repeat. The primary estimates summarize the ten complete, pooled repeats with the arithmetic mean and sample standard deviation. Repeats are dependent. Do not treat them as ten independent cohorts.

1. **Nested model screen.** Within each outer training set, run a shuffled five-fold inner split. Rank predictors and fit classifiers independently in each training partition. Pool inner out-of-fold probabilities and maximize AUC over predictor counts from 1 to 30 for each of the 20 pairs. For the joint selection estimate, also select the pair in this same inner loop. Resolve AUC ties by smaller predictor count, followed by the method and classifier order below. Use the selected configurations fitted on the entire outer training set to predict the outer test set. Repeat the selection with a cap of seven predictors using the same scores. The capped analysis uses the same ranking rules as the main analysis.
2. **RF-RFE count curve.** Repeat filtering and RF-RFE ranking on each outer training set. Evaluate logistic regression for each fixed predictor count from 1 to 30 with variables reselected within the fold. The peak of this curve is descriptive because model size was chosen in the same cohort. For seven predictors, also compare unweighted and balanced logistic regression. Selection frequency is the number of top-seven appearances divided by all 50 outer training folds. Mean and median ranks use the folds in which the feature survived screening.
3. **Fixed model.** Hold the seven selected identities constant across training folds. Fit median imputation, 1st and 99th percentile clipping, and standardization separately on every training split. Fit unweighted L2 logistic regression with C = 1 and the liblinear solver. Evaluate HbA1c, FPG and their combination on identical splits. The six-predictor sensitivity analysis removes only HbA1c and refits without reselection. The paired repeat difference is six minus seven.
4. **Calibration and uncertainty.** Estimate the calibration slope from logistic regression on the predicted logit with a free intercept. Estimate calibration-in-the-large using that logit as an offset with slope fixed to one. Clip probabilities to [0.000001, 0.999999] for the logit transformation. Average the ten held-out probabilities for each person separately for the descriptive curves and bootstrap. Draw 2000 outcome-stratified resamples for model intervals and 5000 per comparator for paired differences, final minus comparator. Both use 2.5th and 97.5th percentiles with fixed predictions. They do not account for refitting or model selection.
5. **Thresholds.** Within each outer training set, obtain inner five-fold predictions for the fixed seven predictors. The screening rule maximizes specificity under sensitivity ≥90% and favors the higher threshold on ties. This equals the highest feasible cutoff. The second rule maximizes Youden’s index. Apply each training-derived cutoff to the outer test fold and pool classifications within repeats. The median cutoff display uses patient-averaged scores and can give different counts from nested validation.
6. **Interpretation.** For descriptive interpretation only, refit the final pipeline on the cohort. For standardized feature j, linear interventional SHAP on the log-odds scale equals the coefficient times the feature’s deviation from its transformed cohort mean. Only the mean absolute value and coefficient summaries are exported. The two missingness-only diagnostics compare retained candidate indicators with all candidate indicators. Neither is part of the seven-predictor model.

## Nested grid and outputs

Every inner and outer training partition excludes predictors with more than 40% missing observations, an absolute difference in missingness between outcome groups above 20 percentage points, a constant observed value, or fewer than five observations in a binary category. Process remaining columns by increasing missingness, breaking ties by the original column name. After median imputation, discard predictors with absolute Spearman correlation above 0.95 with an already retained column. Require 30 surviving predictors per training partition.

The ranking methods are applied in the following order.

1. LASSO uses the absolute standardized logistic coefficient. Select C by three-fold stratified cross-validation in the training partition. Treat absolute values at or below 1e-10 as zero.
2. RF-RFE uses a 180-tree random forest, eliminating 10% of the initial number of eligible predictors per step rounded down, with at least one removed, until one remains. Resolve ties by importance from a separate 300-tree forest and then by column name.
3. XGBoost ranks by feature importance. If either XGBoost or LASSO assigns too few nonzero scores, fill the remaining ranks by decreasing absolute distance between the univariate training AUC and 0.5. Use column name for remaining ties.
4. Consensus ranks by frequency among the top 30 of the preceding three rankings. Resolve ties by mean rank when selected, then by column name.

Classifiers in order are logistic regression, random forest, radial SVM, XGBoost and LightGBM. Fit median imputation and percentile clipping (1st and 99th) on the training partition, adding standardization for logistic regression and SVM. The grid reuses the transformations across prefixes of the same ordered columns. Each repeat pools all five outer test folds before computing AUC, Brier score and average precision.

| Aggregate table | Interpretation |
|---|---|
| `model_screen`, `model_screen_repeats` | 20 combinations with training-selected counts. The unprefixed measures use 1–30. Fields beginning with cap_ use 1–7. The AUC difference is unrestricted minus capped. |
| `joint_summary`, `joint_repeats` | Joint choice of ranking, classifier and count. The main analysis uses scope free. The sensitivity analysis uses scope cap. |
| `outer_selections`, `joint_selections` | Selected counts, inner AUCs and choices for each outer fold under both scopes. The n_zero_filled column counts fallback predictors for each LASSO or XGBoost prefix. |
| `grid_600`, `grid_by_repeat` | Performance of all fixed counts with predictor identities reselected each fold. |
| `training_diagnostics` | Screening counts and ranking diagnostics for 300 partitions. A value of zero for inner denotes an outer training partition. |

## Reproduction details

The primary seed is 20260723. For zero-based outer split index i, the fixed and HbA1c-exclusion models use seed + 1000 × i + 1. Glycemic comparators and nested outer fits use seed + i + 1. Inner partitions add 5000 to the outer seed and inner fits add 100 times their one-based index. The full descriptive fit uses seed + 1000001. Single-model bootstrap draws restart from the primary seed for each model. Paired draws use seed + 2026, proceeding in order through HbA1c, FPG plus HbA1c, then FPG. The separate historical statistical audit is outside this workflow.

The regression comparison and development branches deliberately evaluate two different questions. The fixed identities were informed by the same cohort. The count of seven was selected in this cohort as well. Neither estimate is independent validation.

## Manuscript crosswalk

File stems below refer to CSV tables in the private output directory. The full run produces aggregate tables and a run manifest. Optional plots use the same tables.

| Manuscript item | Main outputs or calculation |
|---|---|
| Figure 1 | Study workflow described above. The original flow diagram is not part of this software release. |
| Figure 2, Tables S5–S6 | `model_screen`, `joint_summary`, `feature_count`, `feature_stability`, `weighting_development` and the corresponding repeat summaries |
| Figure 3, Table S3 | `performance_summary`, `repeat_metrics`, `ROC_PR_curves`, `calibration`, `DCA`. Six quantile bins for calibration. Decision curves compare modeled referral, all and none. |
| Figure 4, Table S4 | `threshold_summary`, `threshold_repeat`, `nested_thresholds`, `threshold_values`, `threshold_grid`, `confusions` |
| Figure 5, Table S2 | `coefficients_SHAP`, `feature_stability`, `missingness_s2`. Only the global importance panel is drawn. |
| Table S1 | `baseline_s1`, `baseline_continuous_s1` with observed denominators |
| Figure S1 | `missingness_summary`, `missingness_repeat` |
| Figures S2–S4 | `distribution_s2`, `spearman_s3`, `spearman_n_s3`, `feature_stability` |
| Figure S5 | `paired_differences` |
| Figure S6 | `threshold_repeat` with simulated test prioritization and counts of positive results outside the prioritized group |
| Figure S7 | `HbA1c_summary`, `HbA1c_repeat`, `HbA1c_paired_repeat` |

With all stages enabled, `--plots` generates 11 grayscale PNGs at 300 dpi. The optional `--color` flag uses the same estimates. The figures are analytical reproductions. Group distributions use medians and interquartile ranges without raw points. Individual SHAP plots and model files are intentionally omitted. Simulation of referrals does not measure actual test utilization, costs or health outcomes.

