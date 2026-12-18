from pathlib import Path
import json
import sys
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_data, split_features_target, NUMERIC_FEATURES, CATEGORICAL_FEATURES

ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
ARTIFACTS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

def build_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
    ])

def build_models(y_train):
    # XGBoost is included as a required project dependency.
    from xgboost import XGBClassifier
    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    scale_pos_weight = negatives / max(positives, 1)
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85,
            objective="binary:logistic", eval_metric="logloss",
            scale_pos_weight=scale_pos_weight, random_state=42,
            n_jobs=-1
        ),
    }

def main():
    df = load_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    metrics = {}
    fitted = {}
    for name, estimator in build_models(y_train).items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
        print(f"\nTraining {name} ...")
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.50).astype(int)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "pr_auc": float(average_precision_score(y_test, probabilities)),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "classification_report": classification_report(
                y_test, predictions, target_names=["No churn", "Churn"],
                output_dict=True, zero_division=0
            ),
        }
        fitted[name] = pipeline
        print(
            f"ROC-AUC={metrics[name]['roc_auc']:.3f} | "
            f"Recall={metrics[name]['recall']:.3f} | "
            f"F1={metrics[name]['f1']:.3f}"
        )

    # Select by ROC-AUC; the dashboard also displays recall because missed churners matter.
    best_name = max(metrics, key=lambda name: metrics[name]["roc_auc"])
    best_model = fitted[best_name]
    joblib.dump(best_model, ARTIFACTS / "best_model.joblib")

    with open(ARTIFACTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "models": metrics}, f, indent=2)

    best_probs = best_model.predict_proba(X_test)[:, 1]
    pd.DataFrame({
        "actual_churn": y_test.values,
        "churn_probability": best_probs,
        "predicted_churn_at_0_50": (best_probs >= 0.50).astype(int),
    }).to_csv(REPORTS / "test_predictions.csv", index=False)

    print(f"\nCalculating permutation importance for {best_name} ...")
    importance = permutation_importance(
        best_model, X_test, y_test, scoring="roc_auc",
        n_repeats=5, random_state=42, n_jobs=-1
    )
    importance_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance_df.to_csv(ARTIFACTS / "feature_importance.csv", index=False)

    print(f"\nBest model: {best_name}")
    print(f"Saved model, metrics, and feature importance under: {ARTIFACTS}")

if __name__ == "__main__":
    main()
