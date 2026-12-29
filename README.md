# Customer Engagement & Product Utilization Analytics for Retention Strategy

Interactive Streamlit dashboard and machine learning pipeline analyzing customer churn across 10,000 European banking customers (France, Germany, Spain).

## Key Insights
- **Overall Churn Rate:** 20.37% (79.63% retained)
- **Engagement Gap:** Inactive customers churn at 26.85% vs. 14.27% for active customers (**1.88x** ratio)
- **Product Depth:** 2 products is the retention sweet spot (7.58% churn), while 3 and 4 products spike to 82.71% and 100.00%
- **High-Balance Risk:** 49.88% of top-quartile balance customers are inactive; Inactive High-Balance customers have the highest churn rate (30.47%)

## Tuned Model Comparison (5-Fold Stratified CV)
| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **0.8633** | **0.8716** | **0.5132** | **0.7666** | **0.6148** |
| Gradient Boosting | 0.8634 | 0.8710 | 0.8008 | 0.4742 | 0.5957 |
| Random Forest | 0.8566 | 0.8618 | 0.5773 | 0.6609 | 0.6163 |
| SVM (RBF) | 0.8486 | 0.8598 | 0.4708 | 0.7518 | 0.5790 |
| AdaBoost | 0.8450 | 0.8503 | 0.7928 | 0.4324 | 0.5596 |
| Logistic Regression | 0.8324 | 0.8364 | 0.4521 | 0.7543 | 0.5654 |
| KNN | 0.8325 | 0.8286 | 0.8780 | 0.2654 | 0.4075 |

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py