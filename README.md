<div align="center">

# 🏦 Customer Engagement & Product Utilization Analytics

**End-to-End Behavioral Churn Analytics, Tuned ML Pipeline & Retention Strategy Dashboard**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ROC--AUC%200.8716-2E3A8C?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

*An end-to-end data science & machine learning project evaluating bank customer retention across 10,000 European banking customers through the lens of engagement depth, product mix, and relationship strength.*

</div>

---

## 📑 Table of Contents
- [Executive Summary](#-executive-summary)
- [Problem Statement & Objectives](#-problem-statement--objectives)
- [End-to-End Workflow Flowchart](#-end-to-end-workflow-flowchart)
- [Dataset Snapshot & Data Quality](#-dataset-snapshot--data-quality)
- [Key Findings & Behavioral KPIs](#-key-findings--behavioral-kpis)
- [Feature Engineering & RSI Formula](#-feature-engineering--rsi-formula)
- [Machine Learning Benchmark](#-machine-learning-benchmark)
- [Risk Tier & Action Framework](#-risk-tier--action-framework)
- [Streamlit Dashboard Modules](#-streamlit-dashboard-modules)
- [Run Locally & Deploy](#-run-locally--deploy)
- [Project Structure](#-project-structure)
- [Strategic Recommendations](#-strategic-recommendations)
- [Limitations & Future Work](#-limitations--future-work)

---

## 📝 Executive Summary

Traditional retention strategies often rely on demographics or account balance alone—yet customers with high balances still churn silently when engagement fades. Using **10,000 European banking records**, this project proves that **activity status** and **optimal product depth** are far stronger indicators of loyalty than balance alone:

- **Inactive customers** churn at **26.85%** vs. **14.27%** for active members (**1.88x** higher risk).
- **Nearly half (49.88%)** of top-quartile balance customers are inactive, making **Inactive High-Balance** customers the single highest-risk segment (**30.47%** churn).
- **2 products** is the clear retention sweet spot (**7.58%** churn), whereas **3 products (82.71%)** and **4 products (100.00%)** spike sharply.
- A hyperparameter-tuned **XGBoost** pipeline achieves **0.8716 Test ROC-AUC** and **76.66% churn Recall**, powering an interactive **Streamlit** dashboard for live risk scoring and targeted retention outreach.

---

## 🎯 Problem Statement & Objectives

Despite holding rich engagement and product-usage data, banks frequently lack:
1. Quantitative clarity on **which behaviors** actually drive retention.
2. Evidence on whether **product depth** reduces churn across all tiers.
3. Proof of whether **high balances alone** guarantee loyalty.

**Core Objectives:**
- Evaluate the relationship between customer engagement (`IsActiveMember`) and churn (`Exited`).
- Measure retention impact across product count (`NumOfProducts`) and credit card ownership (`HasCrCard`).
- Identify **disengaged yet high-value customers** before silent churn occurs.
- Operationalize insights in a live **Streamlit** web application backed by a tuned ML classifier.

---

## 🔄 End-to-End Workflow Flowchart

```mermaid
flowchart TD
    A["📥 Data Ingestion<br/>European_Bank.csv (10,000 × 14)"] --> B["✅ Validation & Cleaning<br/>0 Nulls · 0 Duplicates · Drop Year=2025"]
    B --> C["📊 EDA & Behavioral Profiling<br/>Activity, Product Count, Balance, Geography"]
    C --> D["⚙️ Feature Engineering & KPIs<br/>IsZeroBalance · BalanceToSalaryRatio<br/>TenureToAgeRatio · RelationshipStrengthIndex"]
    D --> E["🔀 Stratified Train/Test Split<br/>80% Train (8,000) / 20% Test (2,000)"]
    E --> F["🧪 5-Fold Stratified CV & Tuning<br/>LogReg · KNN · SVM · AdaBoost<br/>Gradient Boosting · Random Forest · XGBoost"]
    F --> G["🏆 Model Selection<br/>Tuned XGBoost (Test ROC-AUC: 0.8716 | Recall: 76.66%)"]
    G --> H["💾 Export Artifacts<br/>best_churn_model.pkl · european_bank_enriched.csv"]
    H --> I["🖥️ Streamlit Retention Dashboard<br/>Overview · Product Utilization · At-Risk Detector · Live Predictor"]