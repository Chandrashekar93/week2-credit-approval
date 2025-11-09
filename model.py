"""
model.py
- Train logistic regression using a pipeline
- Provide evaluation helpers and coefficient interpretation
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve
)

def train_logistic_regression(preprocessor, X_train, y_train, C=1.0, class_weight='balanced', solver='liblinear', random_state=42):
    """
    Returns trained pipeline (preprocessor + classifier)
    """
    clf = LogisticRegression(C=C, penalty='l2', solver=solver, class_weight=class_weight, random_state=random_state, max_iter=1000)
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    pipe.fit(X_train, y_train)
    return pipe

def evaluate_and_report(pipe, X_test, y_test, threshold=0.5, outdir="figures"):
    import os
    os.makedirs(outdir, exist_ok=True)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    # Save confusion matrix figure
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.imshow(cm, cmap='Blues')
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, val, ha='center', va='center', color='black')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix (threshold={threshold})')
    plt.tight_layout()
    plt.savefig(f"{outdir}/confusion_matrix_thr{threshold:.2f}.png")
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.3f})')
    plt.plot([0,1],[0,1],'--', linewidth=0.7)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{outdir}/roc_curve.png")
    plt.close()

    results = {
        'confusion_matrix': cm,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'roc_auc': roc_auc
    }
    return results, y_prob

def get_feature_names_from_preprocessor(preprocessor, X_columns):
    """
    Returns list of output feature names after ColumnTransformer
    Works for SimpleImputer + OneHotEncoder pipelines used here.
    """
    # numeric features
    num_names = []
    cat_names = []
    # ColumnTransformer stores transformers_ after fit
    transformers = preprocessor.transformers_
    for name, trans, cols in transformers:
        if name == 'num':
            num_names = list(cols)
        elif name == 'cat':
            # get encoder inside pipeline
            # trans is a Pipeline; find OneHotEncoder
            # sklearn >=1.2: OneHotEncoder has get_feature_names_out
            try:
                encoder = trans.named_steps['onehot']
            except Exception:
                # fallback: if pipeline only contains encoder
                encoder = trans
            # get categories and build names
            ohe_names = list(encoder.get_feature_names_out(cols))
            cat_names = ohe_names
    return num_names + cat_names

def extract_coefficients(pipe, X_sample):
    """
    Fit must be called already. Returns dataframe of coefficient, odds ratio, feature name.
    X_sample is the training X (used to derive feature names)
    """
    preproc = pipe.named_steps['preprocessor']
    clf = pipe.named_steps['classifier']
    # obtain feature names
    feature_names = get_feature_names_from_preprocessor(preproc, X_sample.columns)
    coefs = clf.coef_[0]
    odds = np.exp(coefs)
    df = pd.DataFrame({'feature': feature_names, 'coef': coefs, 'odds_ratio': odds})
    return df.sort_values(by='odds_ratio', ascending=False)
