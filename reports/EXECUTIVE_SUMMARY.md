# Executive Summary — Bank Customer Churn Risk Intelligence

## Purpose
The proposed system estimates each customer's probability of churn so that a bank can prioritize retention engagement before a customer leaves.

## Proposed solution
A supervised learning pipeline compares Logistic Regression, Decision Tree, Random Forest and Gradient Boosting. It produces a probability between 0 and 1, a threshold-based churn flag, model performance metrics and permutation-based feature importance. A Streamlit interface supports customer scoring and what-if scenarios.

## Expected stakeholder value
- More focused retention outreach.
- Better prioritization of service and engagement resources.
- A consistent quantitative risk measure.
- Evidence to support product and customer-experience improvements.

## Controls required before real deployment
Use an approved, representative dataset; validate model performance and probability calibration; test fairness across customer groups; protect personal data; document thresholds and retention costs; monitor drift and outcomes; keep a human review step.

## Current project status
The included data is synthetic and intended only to demonstrate the workflow. No actual European Central Bank or bank customer dataset is included. Findings from the demo must not be interpreted as evidence about real customers or institutions.
