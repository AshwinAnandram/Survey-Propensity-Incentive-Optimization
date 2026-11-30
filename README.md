# Survey Participation & Incentive Optimization

## Business problem

Survey programs need to decide whom to invite and what incentive to offer. A single incentive for every invitation may spend more than necessary, while offering too little may reduce participation. This project demonstrates how respondent history and survey context could inform those decisions.

## Data and scope

**All data in this repository is synthetic.** The workbook tables are generated data, not real respondent records. The results are a methods demonstration and should not be interpreted as evidence about actual customers, real savings, or a production policy.

The four source workbooks describe respondents, surveys, invitations, and response outcomes. They are joined at the invitation level. The analysis uses a chronological 70% / 15% / 15% train, validation, and test split so the final evaluation uses later synthetic invitations.

## What the analysis found

The final test period contains **29,944 invitations** and has a **16.9% completion rate**. The propensity model ranks likely completions: the highest-scored tenth completed at **39.6%**, about **2.34 times** the test-period average.

Prior completion history is the clearest descriptive pattern in this synthetic test set: completion was **10.2%** for invitations to respondents with no prior completions and **42.1%** for those with four or more. Completion rates also varied by survey category and device. These are descriptive patterns in generated data, not causal effects or generalizable customer insights.

| Test-period result | Value |
|---|---:|
| Propensity ROC AUC | 0.698 |
| Highest-scored decile completion rate | 39.6% |
| Highest-decile lift over test average | 2.34× |
| Historical incentive spend | $90,486.54 |
| Modeled optimized incentive spend | $17,153.50 |
| Modeled spend reduction | 81.0% |

The spend comparison is a **model-based counterfactual**, not realized or causal savings. The optimizer assigned the minimum candidate incentive of $0.50 to **92.8%** of test decisions. This result depends strongly on how the model represents incentive response and on the assumed economic value of each survey.

### Charts

**Propensity ranking:** completion rises across the score deciles, with the highest-scored tenth completing most often.

![Observed completion rate by propensity decile](survey-participation-optimizer/reports/figures/final_test_lift.png)

**Who completed in the synthetic test set:** prior completion count and survey category show descriptive differences.

![Completion profiles in the synthetic test set](survey-participation-optimizer/reports/figures/completion_profiles.png)

**Incentive response:** these are predictions from the fitted response model, not experimentally measured incentive effects.

![Final response model curve](survey-participation-optimizer/reports/figures/final_response_curve.png)

**Historical versus modeled policy spend:** the optimized bar is a counterfactual estimate under model and value assumptions.

![Historical and modeled optimized spend](survey-participation-optimizer/reports/figures/historical_vs_optimized.png)

### Sensitivity and interpretation

We stress-tested the optimizer by multiplying the model-estimated response change from the $0.50 baseline by 0×, 1×, 2×, and 4×, and scaling survey values to 0.5×, 1×, and 1.5×. These multipliers are illustrative scenarios, not learned causal effects. In the 4× response / 1.5× survey-value scenario, modeled cost reduction falls to about **40.2%**, compared with **81.0%** in the baseline model scenario. Under a flat response assumption, the optimizer assigns $0.50 to every invitation.

![Sensitivity of modeled cost reduction to response and survey value assumptions](survey-participation-optimizer/reports/figures/sensitivity_scenarios.png)

The propensity and incentive-response metrics in the saved test summary are identical. The notebook separately scores both models and confirms that their test probability arrays are exactly equal. This is not a metric-label mix-up; the current fitted response model produces no distinct test scores from the propensity model. Treat its incentive counterfactuals and the resulting savings as unvalidated hypotheses.

## Recommendation

Use the results to design a randomized incentive experiment, not to change incentive policy directly. Include the current practice and several lower and higher incentive levels (for example, $0.50, $2, $4, and $6), randomize within survey category and propensity bands, and predefine measures such as completion rate, cost per completion, and survey value. Use the experiment to estimate the response curve before claiming savings.

## Run the analysis

The executed end-to-end analysis is in [Workflow_Summary.ipynb](survey-participation-optimizer/notebooks/Workflow_Summary.ipynb). It loads the source workbooks, fits both final models, evaluates the temporal test set, generates policy recommendations, and saves the charts and sensitivity outputs shown above.

```bash
python -m pip install -r survey-participation-optimizer/requirements.txt
jupyter notebook survey-participation-optimizer/notebooks/Workflow_Summary.ipynb
```

See [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md) for implementation details, data checks, model definitions, and output locations.
