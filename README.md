# Credit Risk Analysis: Delinquency Prediction

An experimental machine-learning project for screening the risk of customer account delinquency. The repository contains an exploratory script and a reproducible, class-weighted logistic regression evaluation, with a detailed model report and fairness audit.

> **Important:** This project is for educational and research purposes only. The supplied model does not perform well enough for real credit decisions or as a substitute for professional credit-risk assessment.

## Overview

The project uses `Delinquency_prediction_dataset.xlsx` to predict `Delinquent_Account`, where:

- `1` indicates a delinquent account
- `0` indicates a non-delinquent account

The main model script:

1. Validates the workbook and required columns.
2. Median-imputes numeric features and mode-imputes payment-history fields.
3. Standardizes numeric features and one-hot encodes payment-history categories.
4. Trains a regularized logistic regression model with balanced class weights.
5. Reports holdout, cross-validation, baseline, and fairness results as JSON.

## Repository files

| File | Purpose |
|---|---|
| `delinquency_model.py` | Main reproducible model, evaluation, baseline comparison, and fairness audit |
| `EDA.py` | Initial exploratory analysis and correlation calculation |
| `MODEL_JUSTIFICATION_AND_EVALUATION.md` | Model design, evaluation strategy, results, limitations, and conclusion |
| `Delinquency_prediction_dataset.xlsx` | Input workbook |
| `README.md` | Project documentation |

## Features

The model uses the following predictors:

- `Income`
- `Credit_Score`
- `Credit_Utilization`
- `Missed_Payments`
- `Loan_Balance`
- `Debt_to_Income_Ratio`
- `Account_Tenure`
- `Month_1` through `Month_6`

`Customer_ID`, `Age`, `Location`, `Employment_Status`, and `Credit_Card_Type` are excluded from model training. Age, location, and normalized employment status are used only for descriptive subgroup analysis.

## Requirements

- Python 3.10 or later
- `pandas`
- `numpy`
- `scikit-learn`
- `openpyxl`

Install the dependencies:

```powershell
py -m pip install pandas numpy scikit-learn openpyxl
```

## Run the model

From the repository folder:

```powershell
py delinquency_model.py
```

To evaluate another workbook:

```powershell
py delinquency_model.py --workbook "C:\path\to\workbook.xlsx"
```

The script uses a fixed, stratified 75/25 train/test split and a 0.5 classification threshold. Its JSON output includes:

- Dataset and split sizes
- Test-set metrics
- Majority-class baseline metrics
- Training-only five-fold cross-validation
- Confusion matrix
- Fairness metrics by age band, location, and employment status

## Evaluation results

The supplied workbook contains 500 rows and 80 delinquent accounts (16%). The evaluation currently reports poor predictive performance:

| Metric | Logistic regression | Prior baseline |
|---|---:|---:|
| Accuracy | 0.536 | 0.840 |
| Balanced accuracy | 0.481 | 0.500 |
| Precision | 0.148 | 0.000 |
| Recall | 0.400 | 0.000 |
| F1 | 0.216 | 0.000 |
| ROC-AUC | 0.480 | 0.500 |
| PR-AUC | 0.180 | 0.160 |
| Brier score | 0.249 | 0.134 |

The holdout confusion matrix is:

|  | Predicted non-delinquent | Predicted delinquent |
|---|---:|---:|
| Actual non-delinquent | 59 | 46 |
| Actual delinquent | 12 | 8 |

The majority baseline achieves higher accuracy only because it predicts that every customer is non-delinquent. It identifies none of the 20 delinquent customers in the test set.

Full metrics and the five-fold cross-validation summary are available in [MODEL_JUSTIFICATION_AND_EVALUATION.md](MODEL_JUSTIFICATION_AND_EVALUATION.md).

## Exploratory analysis

Run the basic EDA script with:

```powershell
py EDA.py
```

The current script contains a machine-specific workbook path. Update that path in `EDA.py` if you move or run the project on another machine.

## Fairness and limitations

The holdout fairness audit compares:

- Predicted-positive rates
- True-positive rates
- False-positive rates

It covers age bands (`18-39`, `40-59`, `60+`), locations, and normalized employment status.

The supplied test set has only 20 positive cases and very small subgroup counts, so observed disparities are not reliable conclusions. The data also has missing values and may not represent future or independent customer populations.

Before any further use:

- Verify the target definition and feature observation timing.
- Check for temporal or feature leakage.
- Use a larger, representative, time-separated dataset.
- Compare additional baselines and candidate models.
- Calibrate probabilities on separate data.
- Repeat performance and subgroup testing.
- Require human review for any screened risk decisions.

## Methodology summary

- Logistic regression: regularized with `C=0.1`
- Class weighting: balanced
- Training split: 75%
- Test split: 25%
- Cross-validation: shuffled five-fold stratified
- Random seed: 42
- Classification threshold: 0.5

## License

No license has been specified. Add a `LICENSE` file if you want to define how others may use, modify, or redistribute this project.
