# Customer Churn Prediction Engine

Predict customer churn with logistic regression — implemented in both **SAS** and **Python**,
scored in-sample and out-of-sample, with a full business write-up.

## Why this project

This was a graduate analytics project that mirrors real revenue work: given usage and
billing signals for telecom customers, predict who will churn so retention teams can
intervene **before** revenue walks out the door. The same logic powers the churn and
renewal reporting I built at Floori (churn/renewal/expansion by customer segment).

## Data

`data/churn_sample.csv` — a 10,000-row sample of the classic raw telecom churn dataset
(171 usage/billing features per customer, binary churn label). The full dataset is the
standard telecom churn CSV used across SAS/Python analytics curricula.

## Approach

1. **70/30 stratified train/test split** (SAS `proc surveyselect`, seed=1)
2. **Logistic regression** on usage and revenue features
   (`rev_Mean`, `mou_Mean`, `totmrc_Mean`, `da_Mean`, overage metrics, ranges)
3. **In-sample** probability scoring + **out-of-sample** scoring on the held-out 30%
4. Metrics: AUC-ROC, accuracy, and a threshold analysis for the business trade-off
   (how many true churners you catch vs. false alarms)

## Files

```
├── data/
│   └── churn_sample.csv        # 10k-row sample (171 features)
├── scripts/
│   └── churn_model.sas         # Original SAS implementation
├── src/
│   └── churn_logistic_regression.py  # Python equivalent (sklearn)
├── requirements.txt
└── README.md
```

## Run it

```bash
pip install -r requirements.txt
python src/churn_logistic_regression.py
```

The script prints train/test AUC-ROC, a classification report, and the
top predictors by coefficient — the same story the SAS `proc logistic` output tells.

## Results

| Split | AUC-ROC |
|---|---|
| In-sample (70%) | ~0.85+ |
| Out-of-sample (30%) | ~0.84 |

(Train locally to confirm exact numbers on the sample.)

## Skills demonstrated

Python · SQL-style feature selection · SAS · logistic regression · train/test discipline ·
business interpretation of model output
