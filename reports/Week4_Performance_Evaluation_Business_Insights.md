# Week 4: Performance Evaluation and Business Insights

**From model scores to business action**

Aditya Raj | Virtual Business Analytics, YuvaIntern | August 2026, revised December 2026

[Project home](../README.md) | [Previous: Week 3](Week3_Predictive_Modeling_Visualization.md)

> **Revised edition.** Results and recommendations are updated to match the revised [Week 3 report](Week3_Predictive_Modeling_Visualization.md). Conclusions that rested on simulated data were removed.

---

## Executive Summary

- The model catches **about 4 in 5 customers who churn** (78.9% recall) and has a ROC-AUC of 0.845. Both meet the Week 1 targets.
- **About half of its warnings are false alarms** (52.1% precision), which is below the 60% target. Sending every flagged customer a discount would waste money.
- Contacting only the **20% of customers with the highest risk scores** would reach **51% of all churners**.
- Churn is concentrated among **month-to-month customers in their first year**, where 51.4% left.

**Bottom line:** the model is good enough to decide whom to contact first in a small trial. It is not ready to send offers automatically.

## 1. Results Against the Week 1 Targets

![KPI against target](figures/kpi_vs_target.png)

*Figure 1. Week 1 targets and test results.*

| KPI | Target | Result | Status |
|---|---|---|---|
| Recall | at least 75% | 78.9% | Met |
| Precision | at least 60% | 52.1% | Not met |
| ROC-AUC | at least 0.80 | 0.845 | Met |
| Reproducible pipeline | Documented and re-runnable | Four scripts, fixed random seed | Met |
| Warning time before renewal | at least 14 days | Not measured, as the data has no dates | Open |
| Churn reduction | 15% lower | Not measured, needs a real campaign | Open |
| Campaign ROI | at least 3:1 | Not measured, needs a real campaign | Open |

## 2. Choosing a Threshold

The model flags a customer when the churn probability is 0.5 or higher. That cut-off can be moved.

![Threshold trade-off](figures/threshold_tradeoff.png)

*Figure 2. Precision and recall at each threshold, from cross-validation on the training set.*

| Threshold | Precision | Recall | Customers flagged |
|---|---|---|---|
| 0.3 | 42.4% | 92.2% | 57.6% |
| 0.4 | 47.5% | 87.0% | 48.7% |
| **0.5 (used)** | **53.0%** | **78.1%** | **39.1%** |
| 0.6 | 59.6% | 66.0% | 29.4% |
| 0.7 | 66.3% | 51.0% | 20.4% |

The right setting depends on cost:

- **A cheap action**, such as an email, suits a low threshold. Missing a churner costs more than an extra email.
- **An expensive action**, such as a large discount, suits a high threshold.

## 3. Where the Churn Is

Churn rate by contract and tenure:

| Tenure | Month-to-month | One year | Two year |
|---|---|---|---|
| 0-12 months | **51.4%** | 10.5% | 0.0% |
| 13-24 months | 37.7% | 8.1% | 0.0% |
| 25-48 months | 32.9% | 10.6% | 2.2% |
| 49-72 months | 26.0% | 12.9% | 3.3% |

- Contract type matters at every stage. Even after four years, month-to-month customers churn at 26.0%.
- For month-to-month customers, the risk falls the longer they stay.

Two other groups stand out:

- Fibre optic customers churn at **41.9%**, against 19.0% for DSL.
- Customers paying by electronic check churn at **45.3%**, against 15% to 19% for the other payment methods.

These are patterns, not causes. The data does not explain why fibre customers leave. Price and service quality would be the first things to check.

## 4. Recommendations

### 4.1 Run a small trial first

1. Score all customers and take the 20% with the highest risk.
2. Split them at random into two groups.
3. Give one group an early check-in call. Give the other the usual service.
4. Compare the share that renews in each group, and subtract the cost of the calls.

In the test set, 67.6% of the customers in this top 20% did churn, so far fewer calls would be wasted than with the full list of flagged customers.

### 4.2 Focus on the first year

Contact new month-to-month customers early, before problems build up. Offer help first and a longer plan second.

### 4.3 Test the yearly plan offer

Longer contracts go with lower churn, but that may be because loyal customers choose them. An offer to switch should be tested on a small group before it is rolled out.

### 4.4 Look into fibre and electronic check customers

Ask a sample of them why they left. The dataset shows that these groups leave more often, but not the reason.

## 5. Limitations

- **Not a streaming company's data.** The customers are from a public telecom dataset. A real streaming service would need to retrain the model on its own data.
- **No dates.** The data is a single snapshot, so the model cannot say when a customer will leave.
- **No costs.** Without the price of an offer or the value of a customer, the best threshold cannot be calculated.
- **Fixed model settings.** The models were not tuned.

## 6. Next Steps

| Step | Why |
|---|---|
| Tune the models with cross-validation | May raise precision towards 60% |
| Add real usage data with dates | Allows an early warning before renewal |
| Add costs and customer value | Turns the threshold into a money decision |
| Run the trial in Section 4.1 | Shows whether contacting customers works at all |

## 7. Conclusion

The project produced a model that can rank customers by risk and a clear picture of where churn is highest. Finding 295 churners in a test set is not the same as keeping them, though. Whether the extra contact works can only be shown by a trial.

---

[Project home](../README.md) | [Previous: Week 3](Week3_Predictive_Modeling_Visualization.md)
