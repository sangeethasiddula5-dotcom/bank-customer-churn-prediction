# Predictive Modeling and Risk Scoring for Bank Customer Churn

A complete, beginner-friendly machine-learning project with an interactive Streamlit dashboard.

## Project contents
- `data/Bank_Customer_Churn_Demo.csv` — synthetic demonstration dataset (not real customer data).
- `train_model.py` — preprocessing, feature engineering, stratified split, model training and evaluation.
- `app.py` — Streamlit churn-risk calculator, probability distribution, feature importance and what-if simulator.
- `src/model_utils.py` — shared feature engineering and model utilities.
- `reports/` — evaluation outputs are written here after training.
- `requirements.txt` — Python dependencies.

## Important dataset note
The included CSV is **synthetic demo data** created for demonstrating the workflow. It is not sourced from a bank and must not be represented as real customer data. Replace it with an authorized dataset before drawing business conclusions.

Expected dataset columns:
`CustomerId, Surname, CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Exited`

If you have the commonly used `Churn_Modelling.csv`, place it in `data/` and name it `Bank_Customer_Churn.csv`. The training script and app automatically prefer that file when present; otherwise they use the demo CSV.

## Setup
Use Python 3.10 or later.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Train and evaluate
```bash
python train_model.py
```
This trains Logistic Regression, Decision Tree, Random Forest and Gradient Boosting models using a stratified train/test split. It saves:
- `reports/model_comparison.csv`
- `reports/feature_importance.csv`
- `reports/classification_report.txt`
- `reports/roc_curve.png`
- `reports/confusion_matrix.png`

The best model is selected by ROC-AUC and used by the dashboard.

## Launch the dashboard
```bash
streamlit run app.py
```
The app trains a model automatically on first launch if no trained model artifact exists. It provides:
1. Individual customer churn probability and risk band.
2. Customer risk probability distribution.
3. Model feature importance.
4. What-if scenario simulator for engagement and product usage.

## Methodology
1. Data quality checks and missing-value handling.
2. Remove identifier-only fields (`CustomerId`, `Surname`).
3. One-hot encode `Geography` and `Gender`.
4. Create balance-to-salary, product density, engagement-product and age-tenure interaction features.
5. Stratified 80/20 train-test split.
6. Compare Logistic Regression, Decision Tree, Random Forest and Gradient Boosting.
7. Report accuracy, precision, recall, F1 and ROC-AUC.
8. Use permutation importance for model-agnostic interpretability.

## Responsible use and limitations
- A churn probability is a model estimate, not certainty.
- Thresholds should be selected using validation data and the bank's retention costs.
- Demographic variables may introduce fairness concerns. Review performance across relevant groups and obtain appropriate governance approval.
- Do not use synthetic demo data to make customer-level decisions.
- This educational project is not a production banking system or regulatory compliance certification.
