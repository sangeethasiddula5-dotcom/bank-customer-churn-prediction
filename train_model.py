from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, RocCurveDisplay
from src.model_utils import load_data, engineer_features, build_pipeline, evaluate_model, TARGET

def main():
    Path("reports").mkdir(exist_ok=True)
    df = load_data().dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    x = engineer_features(df).drop(columns=[TARGET], errors="ignore")
    y = df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    results, fitted = [], {}
    for name in ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]:
        print(f"Training {name}...")
        model = build_pipeline(name)
        model.fit(x_train, y_train)
        metrics = evaluate_model(model, x_test, y_test)
        results.append({"Model": name, **metrics})
        fitted[name] = model

    comparison = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    comparison.to_csv("reports/model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["Model"]
    best_model = fitted[best_name]
    probabilities = best_model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    with open("reports/classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Selected model: {best_name}\n\n")
        f.write(classification_report(y_test, predictions, zero_division=0))

    # Permutation importance is calculated on the original, engineered input columns.
    perm = permutation_importance(best_model, x_test, y_test, n_repeats=8,
                                  random_state=42, scoring="roc_auc", n_jobs=-1)
    importance = pd.DataFrame({
        "Feature": x_test.columns,
        "Importance": perm.importances_mean
    }).sort_values("Importance", ascending=False)
    importance.to_csv("reports/feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {best_name}")
    fig.tight_layout(); fig.savefig("reports/confusion_matrix.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, probabilities, ax=ax)
    ax.set_title(f"ROC Curve — {best_name}")
    fig.tight_layout(); fig.savefig("reports/roc_curve.png", dpi=160); plt.close(fig)

    print("\nModel comparison:\n", comparison.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print("Reports saved in reports/")

if __name__ == "__main__":
    main()
