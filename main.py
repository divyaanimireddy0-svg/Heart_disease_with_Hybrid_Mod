
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from model import build_hybrid_model, TARGET

DATA_PATH = os.path.join("dataset", "CHD_preprocessed.csv")
MODEL_PATH = "chd_hybrid_model.pkl"


def main():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    if set(y.unique()) - {0, 1}:
        raise ValueError("TenYearCHD must contain only 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = build_hybrid_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = (
        roc_auc_score(y_test, probabilities)
        if len(set(y_test)) == 2 else None
    )

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])

    print("\n===== CHD HYBRID STACKING RESULTS =====")
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc if roc_auc is not None else 'N/A'}")

    print("\nClassification Report")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    print("\nConfusion Matrix")
    print(cm)

    joblib.dump({
        "model": model,
        "feature_names": list(X.columns),
        "target_name": TARGET,
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc
        },
        "confusion_matrix": cm.tolist(),
        "y_test": y_test.tolist(),
        "predictions": predictions.tolist(),
        "probabilities": probabilities.tolist()
    }, MODEL_PATH)

    print(f"\nModel saved: {MODEL_PATH}")
    print("Run: streamlit run app.py")


if __name__ == "__main__":
    main()
