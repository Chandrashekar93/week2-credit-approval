"""
data_utils.py
- Generate synthetic credit application dataset
- Provide EDA functions (summary & save plots)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def generate_synthetic_credit_data(n=2000, seed=42):
    """
    Generate a synthetic credit approval dataset.
    Columns:
      - ApplicantID: int
      - Age: int
      - Gender: categorical ('Male','Female')
      - Income: annual income in $
      - CreditScore: 300-850
      - DebtRatio: debt / income (0-1.5)
      - NumOpenAccounts: integer
      - EmploymentLength: years
      - Purpose: categorical (Car, Home, DebtConsolidation, Education, Other)
      - HasDefaultHistory: 0/1
      - Approved: 0/1 (target)
    """
    np.random.seed(seed)
    ApplicantID = np.arange(1, n+1)
    Gender = np.random.choice(['Male','Female'], size=n, p=[0.52,0.48])
    Age = np.clip((np.random.normal(40, 11, n)).astype(int), 18, 80)
    Income = np.round(np.random.normal(60000, 25000, n)).astype(int)
    Income = np.clip(Income, 8000, 400000)
    CreditScore = np.clip((np.random.normal(680, 60, n)).astype(int), 300, 850)
    DebtRatio = np.round(np.random.beta(2, 5, n) * 1.2, 3)  # 0 - ~1.2
    NumOpenAccounts = np.random.poisson(4, n)
    EmploymentLength = np.clip((np.random.exponential(4, n)).astype(int), 0, 40)
    Purpose = np.random.choice(['Car', 'Home', 'DebtConsolidation', 'Education', 'Other'], n, p=[0.15,0.10,0.4,0.1,0.25])
    HasDefaultHistory = np.random.binomial(1, 0.12, n)

    # Create a target probability using a logistic-like function
    # Higher Income, credit score reduce risk; debt ratio and default history increase risk
    logit = (
        -3.0
        + 0.00002 * Income
        + 0.005 * (CreditScore - 600)
        - 1.5 * HasDefaultHistory
        - 2.0 * (DebtRatio) 
        + 0.02 * EmploymentLength
    )
    # Add some purpose effects
    purpose_effect = {'Car':0.2, 'Home':0.5, 'DebtConsolidation':-0.3, 'Education':-0.1, 'Other':0.0}
    for i,p in enumerate(Purpose):
        logit[i] += purpose_effect[p]
    prob = 1 / (1 + np.exp(-logit))
    Approved = (np.random.rand(n) < prob).astype(int)

    df = pd.DataFrame({
        'ApplicantID': ApplicantID,
        'Gender': Gender,
        'Age': Age,
        'Income': Income,
        'CreditScore': CreditScore,
        'DebtRatio': DebtRatio,
        'NumOpenAccounts': NumOpenAccounts,
        'EmploymentLength': EmploymentLength,
        'Purpose': Purpose,
        'HasDefaultHistory': HasDefaultHistory,
        'Approved': Approved
    })

    # Introduce some missingness realistically
    miss_idx = np.random.choice(df.index, size=int(0.03 * n), replace=False)
    df.loc[miss_idx, 'EmploymentLength'] = np.nan
    miss_idx2 = np.random.choice(df.index, size=int(0.02 * n), replace=False)
    df.loc[miss_idx2, 'Income'] = np.nan

    return df

def save_eda_plots(df, outdir="figures"):
    os.makedirs(outdir, exist_ok=True)
    # Histograms of key numeric features
    num_cols = ['Age','Income','CreditScore','DebtRatio']
    df[num_cols].hist(bins=30, figsize=(10,6))
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "histograms.png"))
    plt.close()

    # Correlation heatmap (simple)
    corr = df.select_dtypes(include=['number']).corr()
    plt.figure(figsize=(6,5))
    plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=45, ha='right')
    plt.yticks(range(len(corr)), corr.columns)
    plt.title("Numeric Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "correlation_matrix.png"))
    plt.close()

def save_df(df, path="data/synthetic_credit.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
