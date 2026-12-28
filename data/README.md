# Data

The CSV files are not stored in this repository. The scripts download or create them.

| File | Where it comes from |
|---|---|
| `telco_customer_churn.csv` | Public dataset by IBM, saved by `src/download_data.py`. Also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| `simulated_streaming_data.csv` | Random practice data, created by `src/data_cleaning_pipeline.py` |
| `churn_data_cleaned.csv` | Merged and cleaned table, created by `src/data_cleaning_pipeline.py` |
| `test_predictions.csv` | Test set probabilities, created by `src/model_pipeline.py` |
| `metrics.json` | All results used in the reports, created by `src/model_pipeline.py`. Stored in this repository |

## Data Dictionary

`churn_data_cleaned.csv` has 7,043 rows (one per customer) and 29 columns.

### From the public dataset

| Column | Type | Meaning |
|---|---|---|
| `customerID` | Text | Unique customer ID, not used by the model |
| `gender` | Category | Male or Female |
| `SeniorCitizen` | 0/1 | 1 if the customer is a senior citizen |
| `Partner`, `Dependents` | Yes/No | Whether the customer has a partner or dependents |
| `tenure` | Number | Months with the company, 0 to 72 |
| `PhoneService`, `MultipleLines` | Category | Phone services |
| `InternetService` | Category | DSL, Fiber Optic or No |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport` | Category | Add-on services |
| `StreamingTV`, `StreamingMovies` | Category | Streaming add-ons |
| `Contract` | Category | Month-To-Month, One Year or Two Year |
| `PaperlessBilling` | Yes/No | Whether bills are paperless |
| `PaymentMethod` | Category | How the customer pays |
| `MonthlyCharges` | Number | Current monthly bill |
| `TotalCharges` | Number | Total billed so far, 0 for brand-new customers |
| `Churn` | Yes/No | **Target:** whether the customer left |

### Simulated (random, not used by the final model)

| Column | Type | Meaning |
|---|---|---|
| `primary_device` | Category | Mobile, Smart TV, Web or Tablet |
| `weekly_viewing_hours` | Number | Hours watched per week |
| `support_tickets` | Number | Support tickets raised |
| `avg_resolution_time` | Number | Average time to close a ticket, 0 if there were none |
| `buffering_events` | Number | Playback problems |
| `on_discount` | 0/1 | 1 if on a promotional price |

### Created during cleaning

| Column | Type | Meaning |
|---|---|---|
| `has_support_history` | 0/1 | 1 if the simulated data has a resolution time |
| `tenure_bucket` | Category | Tenure in four groups: 0-12m, 13-24m, 25-48m, 49-72m |
