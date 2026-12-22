import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from src.model_utils import load_data, engineer_features, build_pipeline, evaluate_model, TARGET

st.set_page_config(page_title="Bank Churn Intelligence", page_icon="🏦", layout="wide")
st.title("🏦 Bank Customer Churn — Predictive Risk Intelligence")
st.caption("Educational demonstration dashboard | Synthetic demo data unless you provide an authorized dataset")

@st.cache_resource
def train_dashboard_model():
    df = load_data().dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    x = engineer_features(df).drop(columns=[TARGET], errors="ignore")
    y = df[TARGET]
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    scores, models = [], {}
    for name in ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]:
        m = build_pipeline(name)
        m.fit(xtr, ytr)
        scores.append({"Model": name, **evaluate_model(m, xte, yte)})
        models[name] = m
    score_df = pd.DataFrame(scores).sort_values("ROC-AUC", ascending=False)
    best_name = score_df.iloc[0]["Model"]
    best = models[best_name]
    perm = permutation_importance(best, xte, yte, n_repeats=5, random_state=42,
                                  scoring="roc_auc", n_jobs=-1)
    imp = pd.DataFrame({"Feature": xte.columns, "Importance": perm.importances_mean})
    imp = imp.sort_values("Importance", ascending=False)
    return df, best, best_name, score_df, imp

try:
    df, model, model_name, scores, importance = train_dashboard_model()
except Exception as e:
    st.error(f"Could not load/train model: {e}")
    st.stop()

st.success(f"Active model: {model_name} | Dataset rows: {len(df):,}")
tab1, tab2, tab3, tab4 = st.tabs(["Customer Risk Calculator", "Risk Distribution", "Model Insights", "What-if Simulator"])

def make_customer(credit, geography, gender, age, tenure, balance, products, card, active, salary):
    return pd.DataFrame([{
        "CreditScore": credit, "Geography": geography, "Gender": gender,
        "Age": age, "Tenure": tenure, "Balance": balance,
        "NumOfProducts": products, "HasCrCard": int(card),
        "IsActiveMember": int(active), "EstimatedSalary": salary
    }])

with tab1:
    st.subheader("Calculate an individual customer's churn risk")
    c1, c2, c3 = st.columns(3)
    with c1:
        credit = st.slider("Credit score", 300, 850, 650)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age", 18, 92, 40)
    with c2:
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Account balance", min_value=0.0, value=75000.0, step=1000.0)
        products = st.slider("Number of products", 1, 4, 2)
    with c3:
        card = st.checkbox("Has credit card", True)
        active = st.checkbox("Active member", True)
        salary = st.number_input("Estimated annual salary", min_value=1.0, value=80000.0, step=1000.0)
    customer = make_customer(credit, geography, gender, age, tenure, balance, products, card, active, salary)
    probability = float(model.predict_proba(engineer_features(customer))[:, 1][0])
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05)
    risk = "High" if probability >= max(threshold, 0.65) else ("Medium" if probability >= threshold else "Low")
    a, b, c = st.columns(3)
    a.metric("Churn probability", f"{probability:.1%}")
    b.metric("Risk category", risk)
    c.metric("Suggested flag", "Potential churn" if probability >= threshold else "Likely retained")
    st.progress(probability, text="Estimated churn probability")
    st.info("Risk bands are illustrative. Set operational thresholds using validation results and the cost of retention actions.")

with tab2:
    st.subheader("Customer churn probability distribution")
    all_x = engineer_features(df).drop(columns=[TARGET], errors="ignore")
    probs = model.predict_proba(all_x)[:, 1]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(probs, bins=25, edgecolor="white")
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Number of customers")
    ax.set_title("Distribution of model-estimated churn risk")
    st.pyplot(fig)
    low = int((probs < 0.30).sum()); med = int(((probs >= 0.30) & (probs < 0.65)).sum())
    high = int((probs >= 0.65).sum())
    x1, x2, x3 = st.columns(3)
    x1.metric("Low risk (<30%)", f"{low:,}")
    x2.metric("Medium risk (30–65%)", f"{med:,}")
    x3.metric("High risk (≥65%)", f"{high:,}")

with tab3:
    st.subheader("Model performance and explainability")
    st.dataframe(scores.style.format({c: "{:.3f}" for c in scores.columns if c != "Model"}), use_container_width=True)
    st.caption("Metrics are measured on a stratified hold-out test set.")
    top = importance.head(12).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top["Feature"], top["Importance"])
    ax.set_xlabel("Permutation importance (ROC-AUC decrease)")
    ax.set_title("Top churn-related features")
    st.pyplot(fig)
    st.markdown("**Interpretation:** permutation importance estimates how much model discrimination changes when a feature is shuffled. It indicates predictive contribution, not causation.")

with tab4:
    st.subheader("Explore how engagement and product changes affect risk")
    st.write("Keep the other customer details fixed and adjust these values.")
    base = make_customer(credit, geography, gender, age, tenure, balance, products, card, active, salary)
    base_prob = float(model.predict_proba(engineer_features(base))[:, 1][0])
    w1, w2 = st.columns(2)
    with w1:
        scenario_active = st.selectbox("Scenario: active member?", ["No", "Yes"], index=int(active))
        scenario_products = st.slider("Scenario: number of products", 1, 4, products, key="scenario_products")
    with w2:
        scenario_tenure = st.slider("Scenario: tenure (years)", 0, 10, tenure, key="scenario_tenure")
        scenario_balance = st.number_input("Scenario: balance", min_value=0.0, value=float(balance), step=1000.0, key="scenario_balance")
    scenario = base.copy()
    scenario["IsActiveMember"] = int(scenario_active == "Yes")
    scenario["NumOfProducts"] = scenario_products
    scenario["Tenure"] = scenario_tenure
    scenario["Balance"] = scenario_balance
    scenario_prob = float(model.predict_proba(engineer_features(scenario))[:, 1][0])
    d1, d2, d3 = st.columns(3)
    d1.metric("Original risk", f"{base_prob:.1%}")
    d2.metric("Scenario risk", f"{scenario_prob:.1%}")
    d3.metric("Change", f"{scenario_prob-base_prob:+.1%}")
    st.caption("What-if outputs are model scenarios, not guaranteed outcomes. They do not prove that changing a feature will cause churn risk to change.")
