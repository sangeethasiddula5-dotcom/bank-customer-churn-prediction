from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

TARGET = "Exited"
RAW_NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
               "HasCrCard", "IsActiveMember", "EstimatedSalary"]
CATEGORICAL = ["Geography", "Gender"]

def load_data():
    preferred = Path("data/Bank_Customer_Churn.csv")
    demo = Path("data/Bank_Customer_Churn_Demo.csv")
    path = preferred if preferred.exists() else demo
    if not path.exists():
        raise FileNotFoundError("No dataset found in the data/ folder.")
    df = pd.read_csv(path)
    required = set(RAW_NUMERIC + CATEGORICAL + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df

def engineer_features(df):
    x = df.copy()
    # Remove fields that identify a person but do not provide useful generalizable signal.
    x = x.drop(columns=[c for c in ["CustomerId", "Surname"] if c in x.columns], errors="ignore")
    salary = pd.to_numeric(x["EstimatedSalary"], errors="coerce").fillna(0).clip(lower=1)
    x["BalanceSalaryRatio"] = pd.to_numeric(x["Balance"], errors="coerce").fillna(0) / salary
    x["ProductDensity"] = pd.to_numeric(x["NumOfProducts"], errors="coerce").fillna(0) / (
        pd.to_numeric(x["Tenure"], errors="coerce").fillna(0) + 1
    )
    x["EngagementProduct"] = (
        pd.to_numeric(x["IsActiveMember"], errors="coerce").fillna(0) *
        pd.to_numeric(x["NumOfProducts"], errors="coerce").fillna(0)
    )
    x["AgeTenureInteraction"] = (
        pd.to_numeric(x["Age"], errors="coerce").fillna(0) *
        pd.to_numeric(x["Tenure"], errors="coerce").fillna(0)
    )
    return x

def build_pipeline(model_name="Random Forest"):
    numeric = RAW_NUMERIC + ["BalanceSalaryRatio", "ProductDensity",
                             "EngagementProduct", "AgeTenureInteraction"]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, CATEGORICAL)
    ])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1200, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=12, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
            max_depth=2, random_state=42)
    }
    return Pipeline([("preprocessor", preprocessor), ("model", models[model_name])])

def evaluate_model(model, x_test, y_test, threshold=0.5):
    prob = model.predict_proba(x_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-Score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob)
    }
