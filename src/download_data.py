"""
Downloads the public Telco Customer Churn dataset (7,043 customers) that IBM
publishes on GitHub and saves it as data/telco_customer_churn.csv.

Run:
    python src/download_data.py
"""

import os
import urllib.request

URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_PATH = os.path.join(DATA_DIR, "telco_customer_churn.csv")


def main():
    if os.path.exists(OUTPUT_PATH):
        print("Dataset already downloaded.")
        return
    urllib.request.urlretrieve(URL, OUTPUT_PATH)
    print("Saved data/telco_customer_churn.csv")


if __name__ == "__main__":
    main()
