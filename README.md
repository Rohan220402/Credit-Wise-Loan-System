# CreditWise Loan System

A machine learning model that predicts whether a loan application should be **Approved** or **Rejected**, using historical applicant data.

## Problem Statement

SecureTrust Bank, a mid-sized lender, offers personal and home loans across urban and rural India. Loan officers verify every application by hand (income proofs, employment details, credit history). The process is slow and inconsistent, and it causes two problems:

1. **Good customers get rejected**, so the bank loses business.
2. **High-risk customers get approved**, so the bank loses money.

The goal is an intelligent loan approval system that learns from past applications and flags each new one as Approved or Rejected before final human verification.

## Dataset

`loan_approval_data.csv` has 1,000 applicants and 20 columns, with some missing values.

| Column | Description |
|---|---|
| Applicant_ID | Unique applicant ID |
| Applicant_Income | Monthly income of applicant |
| Coapplicant_Income | Monthly income of co-applicant |
| Employment_Status | Salaried / Self-Employed / Business |
| Age | Applicant age |
| Marital_Status | Married / Single |
| Dependents | Number of dependents |
| Credit_Score | Credit bureau score |
| Existing_Loans | Number of loans already running |
| DTI_Ratio | Debt-to-income ratio |
| Savings | Savings balance |
| Collateral_Value | Value of collateral provided |
| Loan_Amount | Loan amount requested |
| Loan_Term | Loan duration (months) |
| Loan_Purpose | Home / Education / Personal / Business / Car |
| Property_Area | Urban / Semiurban / Rural |
| Education_Level | Graduate / Not Graduate |
| Gender | Male / Female |
| Employer_Category | Government / Private / Self |
| **Loan_Approved** | **Target**: Yes / No |

## Approach

1. **Cleaning:** dropped `Applicant_ID`, filled missing values with `SimpleImputer`
2. **EDA:** distributions, class balance and correlations (matplotlib, seaborn)
3. **Encoding:** `LabelEncoder` and `OneHotEncoder` for categorical columns
4. **Scaling:** `StandardScaler`
5. **Models:** Logistic Regression, K-Nearest Neighbors, Gaussian Naive Bayes
6. **Feature engineering:** derived features replace raw `Credit_Score`, `Applicant_Income` and `DTI_Ratio`, then the models are retrained

## Results (test set, 200 samples)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** (engineered features) | **0.870** | 0.778 | 0.803 | **0.790** |
| Logistic Regression | 0.865 | 0.783 | 0.770 | 0.777 |
| Naive Bayes | 0.865 | 0.804 | 0.738 | 0.769 |
| KNN | 0.765 | 0.630 | 0.557 | 0.591 |

Logistic Regression with engineered features performed best.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook credit-wise-loan-system-self.ipynb
```
