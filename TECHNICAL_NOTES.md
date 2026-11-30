# Technical Notes: Survey Participation & Incentive Optimization

This document holds implementation details that are not needed in the business-facing [README](README.md). The project data is synthetic; all metric values and policy comparisons are demonstrations only.

## Repository layout

The tracked analysis project is under `survey-participation-optimizer/`:

- `configs/config.yaml`: source workbook paths and temporal split proportions.
- `data/raw/`: four synthetic Excel tables and a data dictionary.
- `src/data/`: source loading, invitation-level assembly, validation, and chronological splitting.
- `src/features/`: propensity and incentive-response feature definitions and preprocessing, plus feature audit.
- `src/models/`: propensity estimators, response estimators, calibration, and tuning helpers.
- `src/evaluation/`: classification, ranking, thresholds, plots, and evaluation summaries.
- `src/optimization/`: category/length economic value rules and incentive candidate scoring.
- `tests/`: executable analysis scripts; despite the directory name, many files are pipeline scripts rather than unit tests.
- `notebooks/Workflow_Summary.ipynb`: self-contained, executed final-system analysis and sensitivity report.
- `evaluation/`: committed model, validation, and final-test CSV/PNG artifacts.
- `reports/`: notebook-generated report tables and figures.

Serialized `.joblib` models are written under `survey-participation-optimizer/models/` when the notebook runs, but are ignored by Git and are not part of the committed inputs. Deployment folders are not represented by tracked deployment artifacts; the repository does not currently include a production deployment implementation.

## Data workflow

1. Read respondent, survey, invitation, and response workbooks.
2. Parse invitation and response timestamps.
3. Join respondent and survey attributes onto invitation rows, then attach the completion outcome by `invitation_id`.
4. Fill missing response outcomes with `completed = 0`.
5. Validate required columns, identifiers, unique invitations, date availability, and binary outcomes.
6. Sort by `invitation_date` and split chronologically using the configured 70% / 15% / 15% proportions.

The model-development sample combines the train and validation periods after model configuration is fixed. The later test period is held out for final scoring and counterfactual scenario analysis.

## Feature and model definitions

### Propensity model

The final propensity estimator is a histogram gradient boosting classifier with median imputation and scaling for numeric features, and most-frequent imputation plus one-hot encoding for categorical features. Its features include respondent age, gender, location, survey context, device, channel, historical engagement, elapsed-time features, and the observed invitation incentive.

Because `incentive_amount` is a feature, the score is conditional on an incentive value already present in the invitation record. If audience selection must happen before an incentive is set, this feature creates a mismatch between the model's use and that decision point; remove it or define the intended baseline incentive explicitly.

### Incentive-response model

The response model uses the same target and most of the same contextual features, plus a squared incentive feature. The intended use is to score each candidate incentive for each test decision. A trained classifier on observational data does not identify causal incentive effects merely because it accepts incentive as a feature.

### Evaluation check and current limitation

The notebook independently loads both fitted models and calls `predict_proba` with each model's own feature list on the same holdout rows. The current test probability arrays are exactly equal (`max absolute difference = 0`), so the identical ROC AUC, PR AUC, log loss, and Brier scores are not caused by copying one model's metric labels into the other. The root cause of the identical predictions has not been established. Until it is investigated, treat the response model as adding no distinct predictive signal at the observed test incentives and treat all counterfactual incentive curves as unvalidated.

The proper next model investigation is to compare transformed feature matrices and fitted estimator structures, check whether the added squared feature is used, and verify how synthetic outcomes were generated. Do not force different predictions solely to make the models look distinct. For real causal response estimates, use randomized incentive assignment or an appropriately designed causal/uplift approach with credible treatment overlap.

## Economic assumptions and optimizer

`src/optimization/economic_value.py` maps survey categories to business-defined economic-value ranges:

| Segment | Categories | Assumed value range |
|---|---|---:|
| B2C | Consumer, Retail | $2–$5 |
| B2B | B2B, Finance, Technology | $15–$30 |
| Healthcare | Healthcare | $50–$100 |

Survey length positions each survey within its category's range. These values are assumptions, not observed revenue or margin.

The optimizer scores the configured incentive grid (`$0.50` through `$15`) and chooses the candidate maximizing:

```text
expected value = predicted completion probability × assumed survey value − incentive cost
```

The candidate grid begins at $0.50 and contains no zero-incentive option. Since the baseline optimizer chooses $0.50 for 92.8% of test decisions, its result is boundary-heavy and depends on incentive-response assumptions. The notebook sensitivity analysis multiplies the model's predicted probability change from the $0.50 candidate by 0×, 1×, 2×, and 4×, and scales survey values by 0.5×, 1×, and 1.5×. These are assumption stress tests, not estimates of actual treatment effects.

## Final test results and reading the artifacts

The held-out synthetic test sample contains 29,944 invitations with a 16.94% completion rate. The final propensity model has ROC AUC 0.698 and PR AUC 0.323. The highest score decile completes at 39.6%, about 2.34 times the test average.

The baseline counterfactual comparison estimates incentive expenditure falling from $90,486.54 to $17,153.50, an 81.0% decrease. The model-based expected value rises from $6,728.61 to $77,305.89 under the assumed value rules. Neither quantity is realized or causal. Do not report them as observed financial impact.

Key outputs:

- `evaluation/final/final_system_test_summary.csv`: aggregate test and policy comparison metrics.
- `evaluation/final/final_propensity_test_deciles.csv`: final score-decile performance.
- `evaluation/final/final_test_optimal_decisions.csv`: row-level counterfactual recommendations.
- `reports/completion_rates_by_group.csv`: observed synthetic test completion rates by descriptive groups.
- `reports/sensitivity_analysis.csv`: policy/cost results across response and value assumptions.
- `reports/figures/`: lift, completion profile, response curve, policy cost, and sensitivity charts.

## Reproducing the notebook

From the repository root:

```bash
python -m pip install -r survey-participation-optimizer/requirements.txt
jupyter notebook survey-participation-optimizer/notebooks/Workflow_Summary.ipynb
```

Run notebook cells in order. The pipeline overwrites the generated final evaluation CSVs, writes model files under the ignored `models/` directory, and updates files under `reports/`. The notebook uses the checked-in source workbooks and has no dependency on a database or external service.
