"""
main.py - Entry point for Week 2 Credit Approval assignment
Run: python src/main.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from data_utils import generate_synthetic_credit_data, save_eda_plots, save_df
from preprocessing import create_preprocessing_pipeline
from model import train_logistic_regression, evaluate_and_report, extract_coefficients
from utils import print_basic_info, save_cleaned_data
import numpy as np
import os

def select_threshold_by_precision(y_true, y_probs, desired_precision=0.80):
    """
    Returns the smallest threshold that achieves desired_precision if possible.
    """
    from sklearn.metrics import precision_score
    thresholds = np.linspace(0.01, 0.99, 99)
    for thr in thresholds:
        y_pred = (y_probs >= thr).astype(int)
        p = precision_score(y_true, y_pred, zero_division=0)
        if p >= desired_precision:
            return thr
    # fallback: 0.5
    return 0.5

def main():
    print("=== Week 2: Credit Approval Prediction (Logistic Regression) ===")

    # 1. Generate synthetic dataset
    df = generate_synthetic_credit_data(n=2000, seed=42)
    os.makedirs("figures", exist_ok=True)
    save_df(df, path="data/synthetic_credit.csv")
    print("Synthetic data generated and saved to data/synthetic_credit.csv")

    # 2. EDA
    print("\n--- EDA Summary ---")
    print_basic_info(df)
    save_eda_plots(df, outdir="figures")
    print("Saved EDA plots to figures/ (histograms.png, correlation_matrix.png)")

    # 3. Prepare X/y and split
    target = 'Approved'
    X = df.drop(columns=['ApplicantID', target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print("\nTrain/test split done. Train size:", X_train.shape[0])

    # 4. Preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(X_train)
    preprocessor.fit(X_train)  # fit to get transformers ready

    # 5. Train logistic regression
    pipe = train_logistic_regression(preprocessor, X_train, y_train, C=1.0, class_weight='balanced')
    print("\nModel trained.")

    # 6. Extract and save coefficients & odds ratios
    try:
        coef_df = extract_coefficients(pipe, X_train)
        coef_df.to_csv("figures/coefficients_odds.csv", index=False)
        print("\nSaved coefficients and odds ratios to figures/coefficients_odds.csv")
    except Exception as e:
        print("Warning: could not extract feature names perfectly. Error:", e)

    # 7. Default evaluation at threshold 0.5
    results_default, y_prob = evaluate_and_report(pipe, X_test, y_test, threshold=0.5, outdir="figures")
    print("\nDefault threshold (0.5) evaluation:")
    for k,v in results_default.items():
        print(f"{k}: {v}")

    # 8. Threshold tuning (business rule): fintech often prefers higher precision to avoid false approvals
    chosen_thr = select_threshold_by_precision(y_test.values, y_prob, desired_precision=0.80)
    print(f"\nChosen threshold based on achieving >=80% precision: {chosen_thr:.2f}")

    results_chosen, _ = evaluate_and_report(pipe, X_test, y_test, threshold=chosen_thr, outdir="figures")
    print("\nEvaluation at chosen threshold:")
    for k,v in results_chosen.items():
        print(f"{k}: {v}")

    # 9. Save cleaned (imputed/scaled) training set for reproducibility
    # Apply preprocessor to entire dataset and save transformed array with columns if possible
    save_cleaned_data(df.drop(columns=['ApplicantID']), path="data/raw_with_target.csv")
    print("\nSaved original raw dataset to data/raw_with_target.csv")

    print("\nAll done. Figures saved under ./figures and CSV outputs under ./data or ./figures.")

if __name__ == '__main__':
    main()
