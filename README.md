 <div align="center">

# 🏦 Bank Retention Analytics

### Predictive Customer Churn Analysis & Intelligent Retention Strategy

**An End-to-End Machine Learning Project for Understanding Customer Behavior, Predicting Churn, and Driving Data-Driven Retention Decisions.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Launch_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://bank-retention-analytics-gzb5iewla5kszmfappqpl36.streamlit.app/)

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Model-2E3A8C?style=for-the-badge)](https://xgboost.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

**[🌐 View Live Application](https://bank-retention-analytics-gzb5iewla5kszmfappqpl36.streamlit.app/) | [📂 GitHub Repository](https://github.com/manmeetmanchanda10016/bank-retention-analytics)**

</div>

---

## 📌 Project Overview

Customer churn is one of the major challenges faced by banking institutions. Acquiring new customers is expensive, making customer retention an important part of long-term business growth.

**Bank Retention Analytics** is an end-to-end Machine Learning project that analyzes customer demographics, financial behavior, engagement patterns, and product utilization to identify customers who are likely to leave a bank.

Instead of simply predicting churn, the project translates machine learning predictions into actionable retention strategies through an interactive Streamlit dashboard.

The primary objective is to move from reactive customer retention to proactive, data-driven decision-making.

### 🌐 Live Application

Experience the deployed application:

**[🚀 Launch Bank Retention Analytics](https://bank-retention-analytics-gzb5iewla5kszmfappqpl36.streamlit.app/)**

Explore customer engagement analytics, product utilization patterns, at-risk customer identification, and interactive churn predictions.

---

## 📊 Key Project Highlights

| Metric | Result |
|---|---:|
| Customer Records | 10,000 |
| Original Dataset Features | 14 |
| Missing Values | 0 |
| Duplicate Records | 0 |
| Best Performing Model | Tuned XGBoost |
| Test ROC-AUC | **0.8716** |
| Churn Recall | **76.66%** |
| Validation Strategy | Stratified 5-Fold CV |
| Train-Test Split | 80:20 |

---

## 🎯 Problem Statement

Banks often possess extensive customer data but struggle to identify the behavioral patterns that indicate potential customer attrition.

This project addresses four important questions:

1. Which customer behaviors are most strongly associated with churn?
2. Does customer engagement influence retention?
3. How does the number of banking products relate to customer loyalty?
4. Can machine learning identify high-risk customers before they leave?

### Project Objectives

- Perform exploratory data analysis to understand customer behavior.
- Identify important customer engagement and financial indicators.
- Engineer meaningful features to improve predictive performance.
- Benchmark multiple machine learning algorithms.
- Optimize the best-performing model using hyperparameter tuning.
- Develop a risk-based retention framework.
- Deploy an interactive dashboard for customer-level churn prediction.

---

## 🔄 End-to-End Machine Learning Workflow

```mermaid
flowchart TD
    A["Raw Customer Dataset"] --> B["Data Cleaning & Validation"]
    B --> C["Exploratory Data Analysis"]
    C --> D["Feature Engineering"]
    D --> E["Train-Test Split"]
    E --> F["Model Benchmarking"]
    F --> G["Cross Validation & Hyperparameter Tuning"]
    G --> H["Final XGBoost Model"]
    H --> I["Model Evaluation"]
    I --> J["Model Serialization"]
    J --> K["Streamlit Dashboard"]
    K --> L["Customer Risk Scoring"]
    L --> M["Targeted Retention Actions"]

    style H fill:#2563eb,color:#fff
    style K fill:#15803d,color:#fff
    style M fill:#7c3aed,color:#fff
```

---

## 📂 Dataset & Data Preparation

The project uses a dataset containing **10,000 European banking customer records** with 14 original attributes.

### Important Features

| Feature | Description |
|---|---|
| CreditScore | Customer credit score |
| Geography | Customer geographical location |
| Gender | Customer gender |
| Age | Customer age |
| Tenure | Years of association with the bank |
| Balance | Customer account balance |
| NumOfProducts | Number of banking products |
| HasCrCard | Credit card ownership |
| IsActiveMember | Customer activity status |
| EstimatedSalary | Estimated customer salary |
| Exited | Target variable indicating churn |

### Data Preparation

- Checked missing values and duplicate records.
- Performed data validation and consistency checks.
- Analyzed customer distributions and behavioral patterns.
- Prepared numerical and categorical features for machine learning.
- Used stratified sampling to preserve target-class proportions.

---

## 🔍 Exploratory Data Analysis & Key Findings

The exploratory analysis revealed several important behavioral patterns.

### 1. Customer Activity & Churn

| Customer Segment | Churn Rate |
|---|---:|
| Active Members | 14.27% |
| Inactive Members | 26.85% |

Inactive customers demonstrate approximately **1.88× higher churn** than active customers.

**Insight:** Customer engagement is an important indicator of retention risk.

### 2. Balance & Customer Engagement

- 49.88% of customers in the top balance quartile are inactive.
- Inactive high-balance customers exhibit a churn rate of 30.47%.

**Insight:** A high account balance does not necessarily indicate strong customer loyalty.

### 3. Product Utilization

| Number of Products | Observed Churn Rate |
|---|---:|
| 2 Products | 7.58% |
| 3 Products | 82.71% |
| 4 Products | 100.00% |

**Insight:** Product count has a non-linear relationship with churn. The observed results highlight the importance of examining product utilization rather than assuming that more products always mean stronger loyalty.

*Note: Segment-level churn rates are descriptive observations, not proof of causation.*

---

## ⚙️ Feature Engineering

Feature engineering was used to capture customer behavior and financial relationships beyond the original dataset attributes.

### Engineered Features

| Feature | Purpose |
|---|---|
| IsZeroBalance | Identifies customers with zero account balance |
| BalanceToSalaryRatio | Captures the relationship between balance and salary |
| TenureToAgeRatio | Represents customer tenure relative to age |
| Relationship Strength Index (RSI) | Provides an additional behavioral relationship-strength indicator |

### Relationship Strength Index (RSI)

The RSI was introduced as an engineered indicator to represent customer relationship strength using behavioral information.

The objective was to move beyond individual demographic and financial attributes and capture a broader view of customer engagement.

---

## 🤖 Machine Learning & Model Benchmarking

Multiple classification algorithms were evaluated to identify the most suitable model for customer churn prediction.

### Models Evaluated

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- AdaBoost
- Gradient Boosting
- Random Forest
- XGBoost

### Model Development Process

1. Stratified 80:20 train-test split.
2. Model training and benchmarking.
3. Stratified 5-fold cross-validation.
4. Hyperparameter optimization.
5. Final model selection.
6. Evaluation on the held-out test dataset.

### Final Model: Tuned XGBoost

| Evaluation Metric | Result |
|---|---:|
| Test ROC-AUC | **0.8716** |
| Churn Recall | **76.66%** |

### Why XGBoost?

- Captures complex non-linear relationships.
- Handles interactions between customer features.
- Provides a powerful gradient-boosting framework.
- Supports feature importance analysis.
- Offers flexible hyperparameter optimization.

### Why Recall Matters

In customer retention, failing to identify a customer who is about to leave can mean losing an opportunity to intervene.

Churn recall measures how many actual churners the model successfully identifies.

ROC-AUC evaluates how effectively the model distinguishes between churn and non-churn customers across classification thresholds.

---

## 🚦 Risk Tier & Action Framework

The project extends churn prediction into a practical customer retention framework.

Rather than treating every customer equally, predictions can support differentiated retention strategies.

| Risk Category | Business Interpretation | Recommended Action |
|---|---|---|
| Low Risk | Stronger retention signals | Maintain engagement |
| Medium Risk | Potential disengagement | Personalized communication |
| High Risk | Elevated churn probability | Targeted retention campaigns |
| Critical Risk | Priority intervention candidate | Proactive relationship management |

### Business Applications

- Prioritize customers requiring attention.
- Identify inactive high-balance customers.
- Support personalized retention campaigns.
- Allocate customer relationship management resources.
- Enable proactive rather than reactive retention strategies.

*Risk categories and actions are decision-support recommendations, not guaranteed predictions of customer behavior.*

---

## 🖥️ Interactive Streamlit Dashboard

The machine learning pipeline is deployed as an interactive web application using Streamlit.

### 🚀 Live Demo

**[Click Here to Explore Bank Retention Analytics](https://bank-retention-analytics-gzb5iewla5kszmfappqpl36.streamlit.app/)**

### Dashboard Modules

| Module | Functionality |
|---|---|
| Executive Overview | Customer analytics and important retention KPIs |
| Product Utilization | Analysis of product usage and customer churn patterns |
| At-Risk Customer Detection | Identification and segmentation of potentially high-risk customers |
| Live Churn Prediction | Customer-level churn prediction using the trained model |

### Application Preview

<!-- Add actual dashboard screenshots here -->

<!-- Example:
![Dashboard Overview](assets/dashboard_overview.png)
![Product Utilization](assets/product_utilization.png)
![Churn Prediction](assets/churn_prediction.png)
-->

*Screenshots of the deployed application can be added here.*

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Model Optimization | Cross-validation, Hyperparameter Tuning |
| Deployment | Streamlit |
| Model Serialization | Pickle |
| Development | Jupyter Notebook, VS Code |

---

## 🚀 Installation & Execution

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/manmeetmanchanda10016/bank-retention-analytics.git
```

### 2. Navigate to the Project Directory

```bash
cd bank-retention-analytics
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Mac/Linux**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The dashboard will open in your default browser.

### 🌐 Access the Deployed Application

The application is publicly hosted on Streamlit Community Cloud.

**Live URL:** [https://bank-retention-analytics-gzb5iewla5kszmfappqpl36.streamlit.app/](https://bank-retention-analytics-gzb5iewla5kszmfappqpl36.streamlit.app/)

No local installation is required to explore the deployed dashboard.

---

## 📁 Project Structure

```text
bank-retention-analytics/
│
├── .streamlit/
│
├── app.py
│
├── best_churn_model.pkl
│
├── european_bank_enriched.csv
│
├── requirements.txt
│
├── .gitignore
│
└── README.md
```

*Update this structure if your actual repository contains additional notebooks, model artifacts, or folders.*

---

## 💡 Business Recommendations

Based on the exploratory analysis and model-driven predictions:

1. **Improve Customer Engagement:** Prioritize inactive customers through personalized communication and engagement initiatives.
2. **Monitor High-Value Customers:** Do not rely solely on account balance when assessing customer loyalty.
3. **Analyze Product Utilization:** Understand why certain product-count segments exhibit elevated churn.
4. **Prioritize Retention Efforts:** Use predicted churn risk to identify customers who may benefit from intervention.
5. **Adopt Data-Driven Decisions:** Integrate predictive analytics into customer relationship management workflows.

---

## ⚠️ Limitations & Future Improvements

Although the project establishes an end-to-end churn prediction workflow, several improvements can extend its capabilities.

- Incorporate more recent and longitudinal customer transaction data.
- Explore explainable AI techniques such as SHAP for individual-level predictions.
- Improve model calibration and evaluate different classification thresholds.
- Introduce cost-sensitive learning to account for the financial impact of churn.
- Develop automated retention campaign recommendations.
- Monitor model performance and data drift over time.
- Integrate real-time customer activity data for dynamic risk assessment.

---

## 🎓 Key Learnings

Through this project, I explored and implemented:

- End-to-end machine learning pipeline development.
- Exploratory data analysis and behavioral segmentation.
- Feature engineering and feature selection.
- Classification model benchmarking.
- Stratified cross-validation and hyperparameter tuning.
- Evaluation of imbalanced classification problems.
- Model serialization and deployment.
- Translating machine learning predictions into business-oriented decisions.

---

<div align="center">

### Turning Customer Data into Actionable Retention Insights.

**Built with Python, Machine Learning & Data Analytics.**

🚀 **[Explore the Live Application](https://bank-retention-analytics-gzb5iewla5kszmfappqpl36.streamlit.app/)**

**[GitHub Repository](https://github.com/manmeetmanchanda10016/bank-retention-analytics)**

</div>