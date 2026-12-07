# Tata Play Subscriber Retention & Support Copilot

## Overview

This project builds an end-to-end Subscriber Retention and Support Copilot for Tata Play using Python, SQL, Machine Learning, and Retrieval-Augmented Generation (RAG).

The system analyzes subscriber and recharge data, predicts customer churn, identifies revenue at risk, classifies customer support tickets, and generates policy-grounded retention recommendations.

## Project Objectives

- Clean and standardize messy subscriber and recharge datasets.
- Store trusted data in a SQLite database.
- Analyze subscriber revenue using SQL queries.
- Predict next-month subscriber churn using Machine Learning.
- Identify high-risk customer segments and revenue at risk.
- Classify customer support tickets.
- Extract structured information using Pydantic.
- Build a policy-based question-answering assistant using RAG.
- Generate retention briefs with recommended actions.

## Technology Stack

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- SQLite
- SQL
- Pydantic
- LangChain Core
- ChromaDB
- ONNX MiniLM embeddings

## Repository Structure

```text
TataPlay-Capstone/
│
├── generate_data.py
├── mock_llm.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── policies/
│   └── tataplay.db
│
├── outputs/
│
├── sql/
│   └── queries.sql
│
└── src/
    ├── clean_data.py
    ├── create_database.py
    ├── run_queries.py
    ├── audit_data.py
    └── verify_clean_data.py
```

## Part A: Data Cleaning and SQL Database

- Audited raw subscriber and recharge datasets.
- Removed exact duplicate records.
- Standardized city names and auto-renew values.
- Corrected invalid age values.
- Converted recharge amounts into numeric values.
- Rebuilt invalid recharge amounts using subscriber monthly recharge values.
- Removed recharge records belonging to unknown subscribers.
- Created a SQLite database containing subscribers, recharges, and plans.
- Developed and executed four SQL analytical queries.

### Part A Results

| Metric | Result |
|---|---:|
| Clean subscribers | 2,400 |
| Clean recharges | 12,985 |
| Churned subscribers | 514 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Successful recharge revenue | ₹64,57,573 |

Missing values were preserved during Part A. No missing-value imputation was performed during data cleaning.
### SQL Query Results

#### Query 1: Revenue by Plan

| Plan | Total Revenue (INR) | Average Revenue (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

#### Query 2: Subscribers Without Successful Recharges

- Identified 76 subscribers who never completed a successful recharge.
- 68 of these subscribers have zero tenure months.

A LEFT JOIN was used to retain subscribers even when they had no successful recharge. An INNER JOIN would exclude those subscribers from the result.

#### Query 3: City-wise Subscriber Revenue Ranking

Used three SQL window functions:

- RANK()
- DENSE_RANK()
- ROW_NUMBER()

These functions help compare subscriber revenue rankings within each city.

ROW_NUMBER() is suitable for selecting exactly one top spender per city when a deterministic tie-breaker is included. RANK() and DENSE_RANK() preserve ties.

#### Query 4: Running Recharge Total

Calculated the cumulative successful recharge amount for subscriber TP00010 using:

- SUM() OVER()
- ORDER BY recharge_date, recharge_id

The final running total was INR 2,490.

### Part A Conclusion

Part A successfully transformed messy raw exports into standardized datasets, created a SQLite database, and executed four SQL analytical queries.

The cleaned database is ready for downstream machine learning and customer retention analysis.