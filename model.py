import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier

TARGET = "TenYearCHD"

def build_hybrid_model():
    # Base model 1: Logistic Regression (scaled numeric features)
    lr_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ))
    ])

    # Base model 2: Random Forest (tree-based model)
    rf_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        ))
    ])

    # Stacking combines both base-model outputs through a meta-model.
    hybrid = StackingClassifier(
        estimators=[
            ("logistic_regression", lr_pipeline),
            ("random_forest", rf_pipeline)
        ],
        final_estimator=LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        stack_method="predict_proba",
        cv=5,
        n_jobs=-1
    )
    return hybrid
