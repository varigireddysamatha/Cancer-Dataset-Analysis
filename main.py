"""
Cancer Patient Data Analysis and Death-Event Prediction
-------------------------------------------------------
Place your CSV file at data/cancer_datasett.csv, then run:
    python main.py
This is an educational ML project, not a clinical decision tool.
"""

from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "cancer_datasett.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TARGET = "event_death"
RANDOM_STATE = 42


def load_and_clean_data(path: Path) -> pd.DataFrame:
    """Load the CSV and apply basic cleaning based on the supplied notebook."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Add your dataset as data/cancer_datasett.csv and run again."
        )

    df = pd.read_csv(path)
    df.columns = (
        df.columns.astype(str).str.strip().str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    # Convert blank strings to missing values and remove exact duplicate rows.
    df = df.replace(r"^\s*$", pd.NA, regex=True).drop_duplicates()

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' is missing. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Normalize known categorical columns when they exist.
    categorical_candidates = [
        "sex", "cancer_type", "stage", "metastasis", "smoking_status",
        "alcohol_use", "family_history", "her2_status", "treatment",
        "vital_status"
    ]
    for col in categorical_candidates:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().str.lower()
            df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "none": pd.NA})

    # Convert columns commonly expected to be numeric.
    numeric_candidates = [
        "age", "grade", "lymph_nodes_positive", "ecog_status",
        "tumor_size_mm", "bmi", "psa_ng_ml", "survival_months",
        TARGET
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Invalid ages are marked missing, following the notebook's validation step.
    if "age" in df.columns:
        df.loc[(df["age"] < 0) | (df["age"] > 120), "age"] = pd.NA

    # The notebook treated event_death values 2 and 3 as 0.
    df[TARGET] = df[TARGET].replace({2: 0, 3: 0})
    df = df[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)

    if df.empty:
        raise ValueError("No valid rows remain after cleaning the target column.")

    return df


def save_eda_reports(df: pd.DataFrame) -> None:
    """Save basic exploratory data analysis tables and plots."""
    REPORT_DIR.mkdir(exist_ok=True)
    df.describe(include="all").transpose().to_csv(REPORT_DIR / "summary_statistics.csv")
    df.isna().sum().rename("missing_count").to_csv(REPORT_DIR / "missing_values.csv")

    if "cancer_type" in df.columns:
        plt.figure(figsize=(10, 5))
        sns.countplot(data=df, y="cancer_type",
                      order=df["cancer_type"].value_counts().index)
        plt.title("Cancer Type Distribution")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "cancer_type_distribution.png", dpi=150)
        plt.close()

    numeric_df = df.select_dtypes(include="number").drop(
        columns=["patient_id"], errors="ignore"
    )
    if not numeric_df.empty:
        plt.figure(figsize=(10, 7))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Numerical Feature Correlation")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=150)
        plt.close()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    scores = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
    }
    if probabilities is not None and y_test.nunique() == 2:
        scores["roc_auc"] = roc_auc_score(y_test, probabilities)

    print(f"\n===== {name} =====")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
    return scores, predictions


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    df = load_and_clean_data(DATA_PATH)
    print("Dataset shape:", df.shape)
    print("\nMissing values:\n", df.isna().sum())
    print("\nTarget distribution:\n", df[TARGET].value_counts())

    save_eda_reports(df)

    # Avoid target leakage: patient ID and vital_status are excluded.
    drop_columns = [TARGET, "patient_id", "vital_status"]
    X = df.drop(columns=drop_columns, errors="ignore")
    y = df[TARGET]

    if y.nunique() < 2:
        raise ValueError("The target must contain both classes (0 and 1).")
    if y.value_counts().min() < 2:
        raise ValueError("Each target class needs at least two rows for a stratified split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=-1
        )
    }

    all_results = []
    fitted_pipelines = {}
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", estimator)
        ])
        pipeline.fit(X_train, y_train)
        scores, predictions = evaluate_model(name, pipeline, X_test, y_test)
        all_results.append(scores)
        fitted_pipelines[name] = pipeline

        safe_name = name.lower().replace(" ", "_")
        plt.figure(figsize=(5, 4))
        sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt="d", cmap="Blues")
        plt.title(f"{name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / f"{safe_name}_confusion_matrix.png", dpi=150)
        plt.close()

    results = pd.DataFrame(all_results).set_index("model")
    results.to_csv(REPORT_DIR / "model_comparison.csv")
    print("\n===== MODEL COMPARISON =====")
    print(results.round(4))

    best_name = results["f1_score"].idxmax()
    best_pipeline = fitted_pipelines[best_name]
    joblib.dump(best_pipeline, MODEL_DIR / "best_model.joblib")

    metadata = {
        "selected_model": best_name,
        "target": TARGET,
        "input_columns": X.columns.tolist(),
        "note": "Educational prediction only; not for diagnosis or treatment decisions."
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"\nBest model by F1-score: {best_name}")
    print(f"Saved model to: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Reports saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
