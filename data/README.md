# Data

This project uses two data sources, joined on a synthetic `customerID`:

1. **`telco_customer_churn.csv`** — the public "Telco Customer Churn" dataset (originally released by IBM, widely hosted on Kaggle). ~7,000 rows with tenure, contract type, monthly charges, payment method, and a churn label.
2. **`simulated_streaming_data.csv`** — streaming-specific engagement fields generated with NumPy: weekly viewing hours, primary device, support ticket count/resolution time, buffering events, and discount status.

Raw and cleaned CSVs are not committed to this repository (see `.gitignore`). To run the pipeline:

1. Download the Telco Customer Churn dataset from Kaggle and save it as `data/telco_customer_churn.csv`.
2. Run `src/data_cleaning_pipeline.py`, which will generate `simulated_streaming_data.csv` and produce the merged, cleaned output at `data/churn_data_cleaned.csv`.

See `reports/Week2_Data_Cleaning_Preparation.md` for the full sourcing rationale and cleaning methodology.
