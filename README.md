# 📉 Customer Churn Prediction System

A machine learning project that predicts whether a telecom customer will churn (leave) or stay, using classification models trained on customer demographic, account, and service data.

## Overview

This project takes a customer-level telecom dataset, cleans and preprocesses it, explores the key drivers of churn, engineers new features, and trains multiple classification models to predict churn — with an emphasis on recall/F1, since missing an actual churner is costly for the business.

## Dataset

- **File:** `customer_churn.csv`
- **Records:** 2,010 customers (synthetic, modeled on the classic Telco Customer Churn structure)
- **Columns:**
  - `CustomerID` — unique customer identifier
  - `Gender`, `SeniorCitizen`, `Partner`, `Dependents` — demographics
  - `Tenure` — months as a customer
  - `PhoneService`, `InternetService`, `OnlineSecurity`, `TechSupport`, `StreamingTV` — services subscribed
  - `Contract`, `PaperlessBilling`, `PaymentMethod` — account details
  - `MonthlyCharges`, `TotalCharges` — billing
  - `Churn` — target variable (Yes/No)

## Project Pipeline

1. **Data Collection** — Load the raw CSV into a pandas DataFrame.
2. **Data Preprocessing** — Remove duplicates, impute missing values (median for numeric, mode for categorical), encode categorical variables (binary → 0/1, multi-category → one-hot), scale numeric features, and split the data with a **stratified** train/test split to preserve the churn ratio.
3. **Exploratory Data Analysis (EDA)** — Churn class balance, monthly charges & tenure vs. churn, churn rate by contract type, and a correlation heatmap against churn.
4. **Feature Engineering** — Add `AvgMonthlySpend` (TotalCharges / Tenure) and a simplified `ContractGroup` (Short-term vs. Long-term).
5. **Model Building** — Train four classifiers: **Logistic Regression**, **Decision Tree**, **Random Forest** (recommended), and **K-Nearest Neighbors**.
6. **Model Evaluation** — Compare models on Accuracy, Precision, Recall, F1 Score, confusion matrices, and ROC/AUC curves.
7. **Conclusion** — Identify the best model and the top churn drivers via feature importance.

## Tech Stack

- Python 3
- pandas, numpy
- matplotlib, seaborn
- scikit-learn (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`)

## Getting Started

```bash
# Clone the repo
git clone <your-repo-url>
cd customer-churn-prediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# Launch the notebook
jupyter notebook Customer_Churn_Prediction.ipynb
```

Make sure `customer_churn.csv` is in the same directory as the notebook before running.

## Results

Key churn drivers confirmed by EDA and feature importance include **contract type** (month-to-month customers churn far more than long-term contract holders), **tenure** (newer customers churn more), and **monthly charges** (higher-paying customers churn more). Of the four models, **Random Forest** generally delivers the strongest F1 score by balancing precision and recall, while Logistic Regression offers a fast, interpretable baseline. ROC/AUC curves and confusion matrices provide a full picture of each model's trade-offs.

## Project Structure

```
.
├── Customer_Churn_Prediction.ipynb   # Main analysis & modeling notebook
├── customer_churn.csv                # Raw dataset
└── README.md
```

## License

This project is open source and available under the [MIT License](LICENSE).
