"""
utils.py
- Helpers for printing EDA results and saving CSVs
"""

import pandas as pd
import os

def print_basic_info(df):
    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes.value_counts())
    print("\nMissing values per column:\n", df.isna().sum())
    print("\nClass distribution (Approved):\n", df['Approved'].value_counts(normalize=True))

def save_cleaned_data(df, path="data/cleaned_credit.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
