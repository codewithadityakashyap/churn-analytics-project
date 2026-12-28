# Customer Churn Prediction

**Which customers are likely to cancel a subscription, and whom should a support team contact first?**

An end-to-end churn analysis in Python, built during my Virtual Business Analytics training at YuvaIntern. It goes from a project plan to data cleaning, model comparison and business recommendations, with one report for each week.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green)

## Results at a Glance

| | |
|---|---|
| **Data** | 7,043 customers from the public Telco Customer Churn dataset |
| **Selected model** | Random Forest, chosen by 5-fold cross-validation |
| **Recall** | 78.9% (295 of 374 churners caught) |
| **ROC-AUC** | 0.845 on 1,409 held-out customers |
| **Precision** | 52.1%, so about half of the warnings are false alarms |
| **Main finding** | 42.7% of month-to-month customers churned, against 2.8% on two-year contracts |

![Churn rate by contract type](reports/figures/churn_by_contract.png)

**What a business could do with it:** contacting only the 20% of customers with the highest risk scores would reach 51% of all churners. The [Week 4 report](reports/Week4_Performance_Evaluation_Business_Insights.md) suggests testing this in a small trial first.

## Weekly Reports

| Week | Report | What it covers |
|---|---|---|
| 1 | [Strategic Roadmap](reports/Week1_Strategic_Roadmap.md) | Business problem, KPI targets, project phases and risks |
| 2 | [Data Cleaning and Preparation](reports/Week2_Data_Cleaning_Preparation.md) | Merging, missing values, outliers and validation checks |
| 3 | [Predictive Modelling and Visualization](reports/Week3_Predictive_Modeling_Visualization.md) | Three models compared, error analysis and feature importance |
| 4 | [Performance and Business Insights](reports/Week4_Performance_Evaluation_Business_Insights.md) | Results against targets, thresholds, recommendations and limits |

## Model Comparison

| Model | CV ROC-AUC | Test ROC-AUC | Test recall | Test precision |
|---|---|---|---|---|
| **Random Forest** | 0.847 | 0.845 | 78.9% | 52.1% |
| Logistic Regression | 0.846 | 0.842 | 79.4% | 49.8% |
| XGBoost | 0.844 | 0.843 | 77.5% | 52.3% |

The three are nearly tied. Random Forest was selected because the rule was to take the best cross-validated ROC-AUC, not because it is clearly better.

## How It Works

```mermaid
flowchart LR
    A[Telco dataset] --> C[Clean and validate]
    B[Simulated streaming fields] --> C
    C --> D[80/20 stratified split]
    D --> E[5-fold cross-validation<br>of 3 models]
    E --> F[Test the selected model]
    F --> G[Charts and reports]
```

- **No data leakage:** scaling and encoding are fitted inside each cross-validation fold.
- **Class imbalance:** only 26.5% of customers churned, so the models use class weighting.
- **Simulated fields:** these are random numbers used to practise merging and cleaning. The final model leaves them out, and adding them did not improve any model.

## Run It Yourself

```bash
git clone https://github.com/codewithadityakashyap/churn-analytics-project.git
cd churn-analytics-project
pip install -r requirements.txt

python src/download_data.py            # get the public dataset
python src/data_cleaning_pipeline.py   # clean and validate
python src/model_pipeline.py           # train and compare, about 1 minute
python src/make_charts.py              # draw the charts
```

## Project Structure

```
churn-analytics-project/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md                      # data sources and data dictionary
│   └── metrics.json                   # every result used in the reports
├── reports/
│   ├── Week1_Strategic_Roadmap.md
│   ├── Week2_Data_Cleaning_Preparation.md
│   ├── Week3_Predictive_Modeling_Visualization.md
│   ├── Week4_Performance_Evaluation_Business_Insights.md
│   └── figures/                       # charts drawn by make_charts.py
└── src/
    ├── download_data.py
    ├── data_cleaning_pipeline.py
    ├── model_pipeline.py
    └── make_charts.py
```

## What Changed Since August

I finished the training project in August 2026 and revised it in December 2026, after finding problems in the first version.

| | August 2026 | December 2026 |
|---|---|---|
| Data behind the results | Smaller synthetic sample (800 test customers) | Full public dataset (1,409 test customers) |
| Text columns | Only 4 encoded, so training failed on the public dataset | All encoded |
| Scaling | Fitted before the train/test split | Fitted on training data only |
| Selected model | Logistic Regression | Random Forest |
| Recall | 66.7% | 78.9% |
| ROC-AUC | 0.70 | 0.845 |

The first version is still in the commit history.

## Limitations

- The customers are from a telecom dataset, not a real streaming service.
- The data has no dates, so the model cannot say when a customer will leave.
- The models use fixed settings and were not tuned.
- No retention campaign was run, so any effect on churn is untested.

## Author

**Aditya Raj**, B.Tech Biotechnology, Delhi Technological University

[GitHub](https://github.com/codewithadityakashyap) | [LinkedIn](https://www.linkedin.com/in/aditya-raj0311/)
