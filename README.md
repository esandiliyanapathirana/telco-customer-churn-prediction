# Telco Customer Churn Prediction

A machine learning project that predicts whether a telecom customer will leave (churn), using the IBM Telco Customer Churn dataset. It was built for the CM2604 Machine Learning coursework.

## Overview

Three classifiers are trained and compared:

- K-Nearest Neighbours (KNN)
- Logistic Regression
- Random Forest

Each model is tested in two settings:

- **Baseline:** default settings
- **Tuned:** GridSearchCV with stratified 5-fold cross-validation, scored on ROC-AUC

## Dataset

- Source: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- 7,043 customers. After cleaning, 7,032 rows and 19 input features remain.
- Target: `Churn` (Yes / No). About 26.6% of customers churn.
- Split: stratified 80/20, so 5,625 rows are used for training and 1,407 for testing.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN (tuned) | 0.781 | 0.589 | 0.583 | 0.586 | 0.823 |
| Logistic Regression (tuned) | 0.800 | 0.640 | 0.570 | 0.603 | 0.835 |
| Random Forest (tuned) | 0.792 | 0.652 | 0.465 | 0.543 | **0.836** |

The tuned Random Forest and Logistic Regression models give the best ROC-AUC. Logistic Regression has the best balance of precision and recall.

## Project structure

```
telco-customer-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── churn_analysis.ipynb
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/esandiliyanapathirana/telco-customer-churn-prediction.git
cd telco-customer-churn-prediction
pip install -r requirements.txt
jupyter notebook notebooks/churn_analysis.ipynb
```

Run all cells from top to bottom. `random_state=42` is used throughout, so the results can be reproduced.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Author

Esandi Liyanapathirana
BSc (Hons) Artificial Intelligence and Data Science, Informatics Institute of Technology (IIT), Colombo
