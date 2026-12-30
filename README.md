# Customer Churn Prediction & Retention Optimization

## Project Overview

This project focuses on predicting customer churn using historical retail transaction data and developing a data-driven retention strategy to improve customer retention and revenue.

The project uses the **Online Retail II dataset** from the UCI Machine Learning Repository. It combines data preprocessing, exploratory data analysis, customer-level feature engineering, machine learning, model evaluation and retention value optimization.

A Streamlit dashboard presents customer churn insights, model comparisons and prioritized retention opportunities.

## Business Objectives

- Identify customers who are likely to churn.
- Understand customer purchasing behaviour.
- Compare machine learning models for churn prediction.
- Estimate the potential financial value of retaining customers.
- Prioritize retention campaigns under a fixed budget.

## Dataset

**Source:** UCI Machine Learning Repository — Online Retail II

The dataset contains retail transactions from December 2009 to December 2011.

Key fields include:

- Invoice
- StockCode
- Description
- Quantity
- InvoiceDate
- Price
- Customer ID
- Country

## Methodology

### 1. Data Cleaning and Preparation

- Combined the two transaction sheets.
- Identified and removed exact duplicate records.
- Examined missing customer identifiers.
- Analysed cancellation transactions, negative quantities and invalid prices.
- Separated product sales from non-product transactions.

### 2. Customer Feature Engineering

Created customer-level features, including:

- Recency
- Frequency
- Monetary value
- Total quantity
- Product diversity
- Country count
- Customer tenure
- Average order value

### 3. Churn Prediction

Implemented and evaluated three machine learning models:

- Logistic Regression
- Random Forest
- Gradient Boosting

An RFM-based baseline was also used for comparison.

A chronological train-test strategy was applied to evaluate performance on a later, unseen customer snapshot.

### 4. Model Evaluation

Models were evaluated using:

- ROC-AUC
- PR-AUC
- Brier Score
- Accuracy
- Precision
- Recall
- F1-score
- Calibration curves

**Gradient Boosting achieved the strongest ROC-AUC and PR-AUC among the three machine learning models on the final test set.**

Final test performance at a classification threshold of 0.60:

| Metric          | Result |
| --------------- | -----: |
| Accuracy        | 70.25% |
| Churn Precision | 65.00% |
| Churn Recall    | 87.16% |
| ROC-AUC         | 0.7740 |
| PR-AUC          | 0.7521 |
| Brier Score     | 0.2145 |

The classification threshold was selected using validation data.

### 5. Retention Strategy Optimization

Developed a customer targeting framework using the following assignment assumptions:

- Retention cost: $15 per customer
- Gross margin: 30%
- Save rate: 25%
- Campaign budget: $1,500
- Maximum contacts: 100 customers

Expected retention value was calculated using churn probability, expected customer spend and the assignment's financial assumptions.

Three targeting policies were compared:

1. Days Since Last Purchase
2. Churn Probability
3. Expected Retention Value

The Expected Retention Value strategy generated the highest estimated net profit among the evaluated policies.

**Estimated results:**

| Metric              |     Result |
| ------------------- | ---------: |
| Customers Contacted |        100 |
| Campaign Budget     |     $1,500 |
| Expected Benefit    | $17,058.62 |
| Expected Net Profit | $15,558.62 |

These are model-based estimates, not experimentally observed campaign outcomes.

## Streamlit Dashboard

The interactive dashboard includes:

- Executive Overview
- Customer Churn Analysis
- Customer Risk Segmentation
- Model Performance Comparison
- Model Calibration
- Retention Strategy Performance
- Customer Retention Target List
- Customer-level CSV Download
- Business Recommendations

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Streamlit

## Project Structure

```text
AntBox_Customer_Churn/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── outputs/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Run the Dashboard Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd AntBox_Customer_Churn
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Streamlit:

```bash
streamlit run app.py
```

## Key Business Takeaway

Customer retention decisions should consider both the likelihood of churn and the expected financial value of a customer.

The project demonstrates how machine learning predictions can support more targeted retention campaigns and help businesses allocate limited retention budgets more effectively.

---

**Project:** Customer Churn Prediction & Retention Optimization
**Tools:** Python, Machine Learning, Pandas, Scikit-learn, Streamlit
