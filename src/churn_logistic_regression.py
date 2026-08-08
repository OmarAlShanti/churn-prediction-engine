"""
Customer churn prediction — logistic regression (Python equivalent of churn_model.sas).

Reads the telecom churn sample, does a stratified 70/30 split, fits a logistic
regression on usage/revenue features, and scores both in-sample and out-of-sample.
Prints AUC-ROC, classification report, and top predictors by coefficient.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "churn_sample.csv")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.replace(r"^\s*$", np.nan, regex=True)
    # Keep only numeric columns; the label is 'churn' (0/1)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df[numeric_cols].dropna(subset=["churn"])
    df = df.fillna(df.median(numeric_only=True))
    return df


def main() -> None:
    df = load_data()
    print(f"Loaded {len(df):,} rows x {df.shape[1]} features")

    y = df["churn"].astype(int)
    X = df.drop(columns=["churn"])

    # Stratified 70/30 split — mirrors proc surveyselect rate=0.7 seed=1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=1, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=2000, random_state=1)
    model.fit(X_train_s, y_train)

    for name, Xs, ys in [("In-sample (70%)", X_train_s, y_train),
                         ("Out-of-sample (30%)", X_test_s, y_test)]:
        probs = model.predict_proba(Xs)[:, 1]
        preds = (probs >= 0.5).astype(int)
        print(f"\n=== {name} ===")
        print(f"AUC-ROC: {roc_auc_score(ys, probs):.4f}")
        print(f"Accuracy: {accuracy_score(ys, preds):.4f}")
        print(classification_report(ys, preds, digits=4))

    coefs = pd.Series(model.coef_[0], index=X.columns).abs().sort_values(ascending=False)
    print("\nTop 10 predictors by |coefficient|:")
    print(coefs.head(10).to_string())


if __name__ == "__main__":
    main()
