# Delinquency prediction: model, justification, and evaluation

## Submitted model logic

Run the evaluation and fairness audit from this folder:

```powershell
python delinquency_model.py
```

Or pass a workbook path with `--workbook`. The script reads
`Delinquent_Account` as the binary target (1 = delinquent), uses a stratified
75/25 train/test split (seed 42), and prints JSON containing test metrics,
training-only five-fold cross-validation, a majority-class baseline, and
subgroup fairness diagnostics.

The model is a regularized logistic regression (`C=0.1`, class-weighted) in a
scikit-learn pipeline. Numeric predictors (`Income`, `Credit_Score`,
`Credit_Utilization`, `Missed_Payments`, `Loan_Balance`,
`Debt_to_Income_Ratio`, and `Account_Tenure`) are median-imputed and scaled.
The six `Month_1`–`Month_6` payment-history fields are mode-imputed and
one-hot encoded. Unknown month categories are tolerated.

Customer ID, age, location, employment status, and credit-card type are not
predictors. Age, location, and normalized employment status are retained only
for the fairness audit. The `EMP` and `employed` spellings are combined for
that audit.

## Why this model

Logistic regression is a transparent, regularized baseline that is more
appropriate for a 500-row dataset than a high-capacity model. Class weighting
helps the learner attend to the minority delinquent class. The preprocessing
and estimator are kept in one pipeline so imputation and scaling are fitted on
training data only. The majority-class dummy model shows why accuracy alone is
misleading with the 16% positive-label rate.

This is an experimental risk-screening baseline, not a credit decision system.
Before relying on it, confirm that the target means the intended outcome and
that the monthly payment fields were available before the prediction date;
otherwise they may leak future information.

## Evaluation strategy

- **Stratified holdout:** Reserve 25% of records for a single untouched test
  split. Report confusion matrix, accuracy, balanced accuracy, precision,
  recall, F1, ROC-AUC, average precision (PR-AUC), and Brier score at a fixed
  0.5 threshold. Compare against a prior-probability dummy classifier.
- **Stability:** On the training partition only, use shuffled five-fold
  stratified cross-validation and report each metric's mean and standard
  deviation. The small number of positive records makes these estimates
  uncertain; use more independently sampled, time-separated data before
  deployment.
- **Fairness:** On the holdout, compare predicted-positive rates (selection
  rates), true-positive rates (equal opportunity), and false-positive rates
  across age bands (18–39, 40–59, 60+), locations, and normalized employment
  groups. Include group sizes and positive-label counts. Treat gaps as prompts
  for investigation, not proof of discrimination or legal conclusions.
- **Improvement gates:** Set business-approved minimums before model
  selection. Provisional review triggers for this educational exercise are
  ROC-AUC below 0.70, F1 below 0.50, balanced accuracy below 0.65, or a
  subgroup max-minus-min gap above 0.10. These are screening thresholds, not
  universal standards. Review recall/precision trade-offs against the cost of
  missed delinquencies and false alarms; assess confidence intervals and avoid
  treating very small subgroups as conclusive.
- **Decision rule:** Do not use the model for consequential decisions if it
  fails the agreed performance, calibration, temporal-validation, or fairness
  requirements. Investigate labels, feature timing, data quality, sample size,
  and group disparities; revise and re-test using new untouched data.

## Results on the supplied workbook

The workbook contains 500 rows, 80 positive labels (16%), and missing values in
`Income` (39), `Credit_Score` (2), and `Loan_Balance` (29). Results below use
the fixed seed and 0.5 threshold in the submitted script.

| Metric | Logistic regression | Prior baseline |
|---|---:|---:|
| Accuracy | 0.536 | 0.840 |
| Balanced accuracy | 0.481 | 0.500 |
| Precision | 0.148 | 0.000 |
| Recall | 0.400 | 0.000 |
| F1 | 0.216 | 0.000 |
| ROC-AUC | 0.480 | 0.500 |
| PR-AUC | 0.180 | 0.160 |
| Brier score (lower is better) | 0.249 | 0.134 |

Model confusion matrix: 59 true negatives, 46 false positives, 12 false
negatives, and 8 true positives. The baseline's 84% accuracy comes from
predicting every customer as non-delinquent; it detects none of the 20
delinquent customers in the test set. Conversely, the model's ROC-AUC below
0.5 and low F1 show poor discrimination and many false alarms. Its Brier score
is also worse than the baseline, so its probabilities are not useful as
calibrated risk estimates.

Five-fold training cross-validation (mean ± standard deviation) gave accuracy
0.581 ± 0.032, balanced accuracy 0.528 ± 0.055, F1 0.247 ± 0.064, ROC-AUC
0.521 ± 0.057, PR-AUC 0.204 ± 0.032, and Brier score 0.245 ± 0.012. The near
chance ROC-AUC and weak F1 across folds indicate that the result is not just a
single unlucky holdout.

On the holdout, predicted-positive rates ranged from 0.420 to 0.450 across age
bands (gap 0.030), 0.375 to 0.545 across locations (gap 0.170), and 0.261 to
0.562 across normalized employment groups (gap 0.302). Employment-group TPRs
also ranged from 0.000 to 0.667; location TPRs ranged from 0.167 to 0.667.
Positive-label subgroup counts were only 2–6 per location and 3–6 per
employment category (age-band counts: 9, 3, and 8). These are warning signals
to investigate, not reliable findings: the test set has only 20 positive
cases and subgroup positive counts are small. The JSON fairness tables from
the script include the group counts and per-group rates.

## Conclusion

This model fails the provisional performance gates and should **not** be used
to assess or make credit decisions. The supplied data shows little predictive
signal, and the observed subgroup differences are too unstable to clear
fairness review. Obtain a larger, representative, time-stamped dataset with a
verified target; validate on a later period; compare simpler baselines and
candidate models; calibrate probabilities on separate data; then repeat
performance and subgroup testing before any controlled, human-reviewed pilot.
