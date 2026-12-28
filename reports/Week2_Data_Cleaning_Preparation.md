# Week 2: Data Acquisition, Cleaning and Preparation

**Building a clean, analysis-ready customer table**

Aditya Raj | Virtual Business Analytics, YuvaIntern | August 2026, revised December 2026

[Project home](../README.md) | [Previous: Week 1](Week1_Strategic_Roadmap.md) | [Next: Week 3](Week3_Predictive_Modeling_Visualization.md)

> **Revised edition.** The cleaning steps are the same as in August. The counts now come from running the script on the full public dataset. Scaling and encoding moved to the modelling step, for the reason given in Section 6.

---

## 1. Goal

Before any model can be trained, the raw data has to be pulled together, checked and fixed. This report covers where the data came from, what was wrong with it and how each problem was handled in Python.

The code is in [`src/data_cleaning_pipeline.py`](../src/data_cleaning_pipeline.py). It takes two inputs and writes one table with **one row per customer: 7,043 rows and 29 columns**.

## 2. Data Sources

### 2.1 Public dataset: Telco Customer Churn

IBM released this dataset and it is widely used for churn practice. Each of its 7,043 rows is one customer, with tenure, contract type, monthly charges, payment method, services used and whether they churned.

It comes from telecom, not streaming. The billing pattern is similar, though: customers pay on a recurring plan and can cancel.

### 2.2 Simulated streaming data

The public dataset says nothing about viewing habits. I generated these fields with NumPy so that the pipeline could be built and tested with them:

| Field | How it is generated |
|---|---|
| `primary_device` | Random choice of mobile, smart TV, web or tablet |
| `weekly_viewing_hours` | Gamma distribution, so a few people watch a lot |
| `support_tickets` | Poisson distribution, average 0.8 |
| `avg_resolution_time` | Gamma distribution, blank if there are no tickets |
| `buffering_events` | Poisson distribution, average 1.5 |
| `on_discount` | 30% of customers |

**These values are random and have no link to churn.** They are useful for testing the code, not for drawing conclusions. Week 3 checks this and leaves them out of the final model.

## 3. Loading and Merging

The two tables are joined on `customerID`. A left join keeps every telecom customer, even if a matching row were missing.

```python
df = telco.merge(streaming, on="customerID", how="left")
```

A repeated ID in either table would create extra rows, so the script checks at the end that every `customerID` is unique.

## 4. Cleaning

### 4.1 Missing values

Each column was treated separately, because the right fix depends on why the value is missing.

| Column | Missing | Why | Treatment |
|---|---|---|---|
| `TotalCharges` | 11 | Blank text for customers with zero months of tenure | Filled with 0, since they have not been billed yet |
| `avg_resolution_time` | 3,166 | The customer never contacted support | Filled with 0, plus a `has_support_history` flag |
| `weekly_viewing_hours` | 35 | Gaps added on purpose to the simulated data | Filled with the median for the same device type |
| `PaymentMethod` | 0 | Nothing missing in this data | The script would use the most common value |

The 11 blanks in `TotalCharges` are easy to miss. Pandas reads the column as text, so `isnull()` reports nothing missing until the column is converted to numbers:

```python
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)
```

### 4.2 Outliers

I used the interquartile range (IQR) rule. It does not assume a normal distribution, and billing data is rarely normal.

| Column | Allowed range | Outliers found | Action |
|---|---|---|---|
| `MonthlyCharges` | -46.0 to 171.4 | 0 | None needed. The script caps values outside the range |
| `TotalCharges` | -4,683.5 to 8,868.7 | 0 | None needed |
| `weekly_viewing_hours` | -6.4 to 21.0 | 249 | Kept, since heavy viewers are plausible customers |

### 4.3 Text labels and duplicates

Labels were trimmed and given consistent capitals, so that "Yes" and "yes " could not become two categories. No duplicate customers were found.

## 5. Feature Engineering

One feature was added. `tenure_bucket` groups customers by how long they have stayed:

| Tenure bucket | Customers | Churn rate |
|---|---|---|
| 0-12 months | 2,186 | 47.4% |
| 13-24 months | 1,024 | 28.7% |
| 25-48 months | 1,594 | 20.4% |
| 49-72 months | 2,239 | 9.5% |

Nearly half of the customers in their first year churned.

## 6. Why Scaling and Encoding Moved to Week 3

In the first version, numbers were scaled and categories encoded here, before the train/test split. That lets information from the test set leak into training, because the scaler has already seen the test customers' averages.

Both steps now sit inside the model pipeline and are fitted on training data only. This also fixed a bug: the first version encoded only 4 of the text columns, so model training stopped with an error on columns such as `gender`.

## 7. Validation

The script stops if any of these checks fail:

```python
assert df[["customerID", "Churn"]].isnull().sum().sum() == 0
assert df.shape[0] > 0
assert df["customerID"].is_unique
assert df.isnull().sum().sum() == 0
```

A description of every column is in the [data dictionary](../data/README.md).

## 8. What I Learnt

- A blank does not always mean zero. For a new customer it means "not billed yet", while for viewing hours it means "not recorded".
- `isnull()` can report zero missing values and still be wrong if the column was read as text.
- A statistical rule only flags unusual values. Whether to keep them is a judgement about the business.

---

[Project home](../README.md) | [Previous: Week 1](Week1_Strategic_Roadmap.md) | [Next: Week 3](Week3_Predictive_Modeling_Visualization.md)
