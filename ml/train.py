# fmt: off
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# fmt: on

import pandas as pd
import numpy as np
import sqlite3
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score
)

DB_PATH    = '../data/insurance.db'
MODEL_PATH = 'models/claim_model.pkl'
COLS_PATH  = 'models/feature_columns.pkl'

# These are the exact columns the model trains on
FEATURE_COLS = [
    'age_encoded',
    'experience_encoded',
    'education_encoded',
    'income_encoded',
    'gender_male',
    'vehicle_type_suv',
    'vehicle_year_before',
    'credit_score_norm',
    'mileage_norm',
    'basic_risk_score',
    'is_high_risk',
    'has_violations',
    'SPEEDING_VIOLATIONS',
    'DUIS',
    'PAST_ACCIDENTS',
    'MARRIED',
    'CHILDREN',
]


def train_model():
    print("=" * 50)
    print("ML TRAINING — Random Forest Classifier")
    print("=" * 50)

    # ── LOAD DATA FROM GOLD TABLE ─────────────────────
    print("\n[1/5] Loading data from gold table...")
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql('SELECT * FROM gold', conn)
    conn.close()

    print(f"  Total rows loaded : {len(df)}")
    print(f"  Claim rate        : {df['OUTCOME'].mean()*100:.1f}%")

    # ── PREPARE FEATURES ──────────────────────────────
    print("\n[2/5] Preparing features...")
    X = df[FEATURE_COLS].copy()
    y = df['OUTCOME'].copy()

    # Fill any remaining nulls with column median
    for col in X.columns:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())

    print(f"  Features used     : {len(FEATURE_COLS)}")
    print(f"  Feature columns   : {FEATURE_COLS}")

    # ── SPLIT DATA ────────────────────────────────────
    print("\n[3/5] Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,      # 80% train, 20% test
        random_state=42,    # fixed seed for reproducibility
        stratify=y          # keep same claim ratio in both sets
    )
    print(f"  Training rows     : {len(X_train)}")
    print(f"  Testing rows      : {len(X_test)}")

    # ── TRAIN MODEL ───────────────────────────────────
    print("\n[4/5] Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,   # 100 decision trees
        max_depth=10,       # max depth per tree
        random_state=42,
        n_jobs=-1,          # use all CPU cores
        class_weight='balanced'  # handles imbalanced claims
    )
    model.fit(X_train, y_train)
    print("  Training complete!")

    # ── EVALUATE MODEL ────────────────────────────────
    print("\n[5/5] Evaluating model...")
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    accuracy  = accuracy_score(y_test, y_pred)
    roc_auc   = roc_auc_score(y_test, y_pred_prob)

    print(f"\n  Accuracy          : {accuracy*100:.2f}%")
    print(f"  ROC-AUC Score     : {roc_auc:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=['No Claim', 'Claim']))

    print(f"\n  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  True Negative  (correct no-claim) : {cm[0][0]}")
    print(f"  False Positive (wrongly flagged)  : {cm[0][1]}")
    print(f"  False Negative (missed claims)    : {cm[1][0]}")
    print(f"  True Positive  (correct claim)    : {cm[1][1]}")

    # ── FEATURE IMPORTANCE ────────────────────────────
    print(f"\n  Top 5 most important features:")
    importances = pd.Series(
        model.feature_importances_,
        index=FEATURE_COLS
    ).sort_values(ascending=False)

    for feat, score in importances.head(5).items():
        print(f"    {feat:30s}: {score:.4f}")

    # ── SAVE MODEL ────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    joblib.dump(model,        MODEL_PATH)
    joblib.dump(FEATURE_COLS, COLS_PATH)

    print(f"\n  Model saved to    : {MODEL_PATH}")
    print(f"  Columns saved to  : {COLS_PATH}")
    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)

    return model, accuracy, roc_auc


if __name__ == '__main__':
    train_model()