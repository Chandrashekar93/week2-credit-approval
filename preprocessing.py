"""
preprocessing.py
- Build ColumnTransformer + Pipeline for imputing, encoding, scaling
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def create_preprocessing_pipeline(X):
    # Identify column types
    numeric_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
    # remove target if present
    if 'Approved' in numeric_cols:
        numeric_cols.remove('Approved')
    categorical_cols = X.select_dtypes(include=['object','category']).columns.tolist()

    # numeric transformer: median impute + standard scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # categorical transformer: most frequent impute + onehot
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ], remainder='drop', sparse_threshold=0)

    return preprocessor
