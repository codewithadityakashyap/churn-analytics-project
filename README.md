# Customer Churn Analytics — Streaming Subscription Service

A four-week, end-to-end business analytics project: predicting and reducing customer churn for a subscription-based streaming service using Python (Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn).

The project moves from a strategic roadmap → data cleaning → predictive modeling → final business insights, with each week's deliverable documented in `reports/`.

## Project Summary

Subscription businesses live or die on retention, not just acquisition. This project builds a churn-prediction pipeline that:

- Identifies which subscribers are likely to cancel, with enough lead time (~30 days) for the business to act
- Ranks the key drivers of churn (contract type, tenure, engagement, support history)
- Compares three candidate models (Logistic Regression, Random Forest, XGBoost) and selects the best one based on recall and ROC-AUC — not raw accuracy
- Translates model output into visualizations and concrete, prioritized business recommendations

**Final result:** A Logistic Regression model that correctly identifies ~67% of customers who go on to churn (recall), with an ROC-AUC of 0.70, and roughly 30 days of lead time before renewal — enough to support a targeted retention pilot today, with a clear roadmap to close the remaining performance gap.

## Repository Structure

```
churn-analytics-project/
├── README.md
├── requirements.txt
├── data/                    # raw + cleaned datasets (see data/README.md)
├── src/
│   ├── data_cleaning_pipeline.py   # Week 2 — cleaning, feature engineering
│   ├── model_pipeline.py           # Week 3 — training & evaluation
│   └── make_charts.py              # Week 4 — KPI & threshold visualizations
├── notebooks/               # exploratory notebooks (optional)
└── reports/
    ├── Week1_Strategic_Roadmap.md
    ├── Week2_Data_Cleaning_Preparation.md
    ├── Week3_Predictive_Modeling_Visualization.md
    └── Week4_Performance_Evaluation_Business_Insights.md
```

## Weekly Breakdown

| Week | Focus | Deliverable |
|---|---|---|
| **Week 1** | Strategic Roadmap | Business problem framing, KPI targets, 5-phase technical plan, risk register |
| **Week 2** | Data Cleaning & Preparation | Merged, cleaned, feature-engineered dataset + data dictionary |
| **Week 3** | Predictive Modeling & Visualization | Trained & compared 3 models; selected Logistic Regression; built evaluation charts |
| **Week 4** | Performance Evaluation & Business Insights | Scored model against Week 1 KPIs; translated findings into a prioritized action plan |

## Key Metrics vs. Targets

| KPI | Target | Actual | Status |
|---|---|---|---|
| Recall (Churn class) | ≥ 75% | 66.7% | Below target |
| Precision (Churn class) | ≥ 60% | 45.5% | Below target |
| ROC-AUC | ≥ 0.80 | 0.70 | Below target |
| Lead Time on Risk Flag | ≥ 14 days | ~30 days | Met |
| Reproducible Pipeline | Documented & re-runnable | Yes | Met |

## Getting Started

```bash
git clone https://github.com/codewithadityakashyap/churn-analytics-project.git
cd churn-analytics-project
pip install -r requirements.txt

# Run the pipeline end to end
python src/data_cleaning_pipeline.py
python src/model_pipeline.py
python src/make_charts.py
```

## Data Sources

- **Telco Customer Churn** (IBM, via Kaggle) — public benchmark dataset used as the churn/billing backbone
- **Simulated streaming engagement data** — generated with NumPy to represent viewing hours, device usage, support tickets, and buffering events, standing in for the streaming-specific signals a real production system would provide

See `reports/Week2_Data_Cleaning_Preparation.md` for full sourcing and cleaning details.

## Tech Stack

Python 3 · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn

## Author

Aditya Kashyap
