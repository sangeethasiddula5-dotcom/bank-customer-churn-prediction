# Research Report: Predictive Modeling and Risk Scoring for Bank Customer Churn

## Abstract
This project develops a supervised machine-learning workflow to estimate the probability that a retail banking customer will churn. It compares interpretable and tree-based classifiers and presents customer-level risk estimates through a Streamlit dashboard.

## 1. Introduction
Customer churn can reduce customer lifetime value, revenue stability and future cross-selling opportunities. Predictive analytics can help a bank prioritize early retention engagement.

## 2. Problem statement and objectives
Build a model that predicts `Exited`, produces a probability score, identifies predictive drivers and supports scenario analysis. Secondary goals include balancing false positives and false negatives and communicating model limitations.

## 3. Dataset
Document the source, access date, row count, target distribution, data dictionary and data permissions. The included dataset is synthetic demonstration data and must not be described as actual bank data.

## 4. Methodology
- Check missing values, duplicates, data types and target balance.
- Remove customer identifiers and surname.
- One-hot encode geography and gender.
- Engineer balance/salary ratio, product density, engagement-product and age-tenure interaction.
- Use a stratified 80/20 train-test split.
- Compare Logistic Regression, Decision Tree, Random Forest and Gradient Boosting.
- Evaluate accuracy, precision, recall, F1-score and ROC-AUC.
- Use permutation importance to explain predictive contribution.

## 5. Results
Run `python train_model.py` and insert the generated model comparison table, confusion matrix and ROC curve here. Do not invent results; report metrics produced by the selected dataset and run.

## 6. Business recommendations
Use high-risk scores to prioritize human-reviewed retention outreach. Test personalized service, product-fit reviews and engagement campaigns. Monitor campaign conversion and incremental retention rather than assuming that model scores guarantee outcomes.

## 7. Governance, fairness and limitations
Review false-positive and false-negative costs, calibration, drift, subgroup performance, privacy, consent and explainability. Demographic features require fairness review. Synthetic data is suitable only for demonstration.

## 8. Conclusion
A churn-risk model can support proactive retention when it is validated, monitored and integrated with responsible customer engagement practices.
