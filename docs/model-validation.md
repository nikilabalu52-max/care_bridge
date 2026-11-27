# Readmission Model Validation Report

## Scope

This report evaluates the demonstration Logistic Regression model trained from the UCI Diabetes 130-US Hospitals dataset. The positive class is a dataset readmission label of `<30`; `>30` and `NO` are negative. Encounter and patient identifiers are excluded from model features.

## Method

The pipeline uses age, gender, prior inpatient-visit count, medication count, medication-change indicator, length of stay, primary diagnosis, and medical specialty. Numeric fields are median-imputed and standardized; categorical fields are most-frequent-imputed and one-hot encoded. Logistic Regression uses class weighting to address class imbalance.

Evaluation uses a single 80/20 `GroupShuffleSplit` partition grouped by `patient_nbr`, so encounters from a patient cannot cross the training and test partitions. Metrics below use the held-out encounters at a fixed probability threshold of 0.50. The saved model is fitted only on the training partition. This is a baseline evaluation, not clinical or external validation.

## Results

| Metric | Holdout result |
|---|---:|
| Training encounters | 81,278 |
| Test encounters | 20,488 |
| Training patients | 57,214 |
| Test patients | 14,304 |
| Positive rate in test set | 11.55% |
| ROC-AUC | 0.6415 |
| PR-AUC | 0.2118 |
| Balanced accuracy | 0.5982 |
| Precision | 0.1718 |
| Recall | 0.5302 |
| F1 | 0.2595 |
| Brier score | 0.2302 |

Confusion matrix at threshold 0.50: 12,071 true negatives, 6,050 false positives, 1,112 false negatives, and 1,255 true positives.

## Interpretation and Limitations

This is a modest baseline: at the selected threshold, it identifies about half of positive cases but generates many false positives. The precision-recall result should be compared with the 11.55% test-set prevalence; threshold selection requires an explicit clinical and operational trade-off. Class weighting can affect probability calibration, and this report does not include calibration curves, subgroup fairness analysis, temporal validation, or external-hospital validation. The dataset is historical and does not establish that a prediction or intervention improves patient outcomes. Risk categories are illustrative only. Do not use this model to make autonomous clinical decisions.
