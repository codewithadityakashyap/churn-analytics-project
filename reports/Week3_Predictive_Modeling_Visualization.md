# Week 3: Predictive Modelling and Visualization

**Building and comparing three churn prediction models**

Aditya Raj | Virtual Business Analytics, YuvaIntern | August 2026, revised December 2026

[Project home](../README.md) | [Previous: Week 2](Week2_Data_Cleaning_Preparation.md) | [Next: Week 4](Week4_Performance_Evaluation_Business_Insights.md)

> **Revised edition.** The August version of this report used a smaller synthetic sample and selected Logistic Regression (66.7% recall, 0.70 ROC-AUC). This edition uses the full public dataset and corrected code, so the results and the selected model are different. The [project home](../README.md#what-changed-since-august) compares the two.

---

## 1. Framing the Problem

A customer either cancels or stays, so this is a **binary classification** problem. The model gives each customer a churn probability between 0 and 1. That is more useful than a plain yes or no, because the business can rank customers and start with the riskiest.

Of the 7,043 customers, **26.5% churned**.

## 2. A First Look: Churn by Contract

![Churn rate by contract type](figures/churn_by_contract.png)

*Figure 1. Churn rate by contract type, straight from the data.*

| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 3,875 | 42.7% |
| One year | 1,473 | 11.3% |
| Two year | 1,695 | 2.8% |

This does not prove that longer contracts make people stay. Customers who already plan to stay may be the ones who choose a longer contract.

## 3. Method

### 3.1 Models

| Model | Why it was included |
|---|---|
| Logistic Regression | Simple baseline that is easy to explain |
| Random Forest | Can pick up non-linear patterns and combinations of features |
| XGBoost | Often strong on tabular data like this |

### 3.2 Splitting the data

- **Training set:** 5,634 customers (80%)
- **Test set:** 1,409 customers (20%), used only for the final score

The split is stratified, so both sets have the same share of churners.

### 3.3 Class imbalance

Only about one customer in four churns. A model that always answered "stays" would be 73% accurate and catch nobody. Each model therefore uses class weighting, which makes missing a churner count more during training.

### 3.4 Avoiding data leakage

Scaling and one-hot encoding sit inside a scikit-learn `Pipeline`. In cross-validation, each fold fits them on its own training rows, so no information from the held-out rows gets in.

```python
Pipeline([("prep", build_preprocessor(X)), ("model", model)])
```

### 3.5 Choosing the winner

The models were compared with 5-fold cross-validation on the training set. The one with the best average ROC-AUC was selected before looking at the test set.

## 4. Results

### 4.1 Cross-validation (5,634 training customers)

| Model | ROC-AUC | Recall | Precision |
|---|---|---|---|
| **Random Forest (selected)** | **0.847** ± 0.012 | 78.1% | 53.0% |
| Logistic Regression | 0.846 ± 0.011 | 79.7% | 51.7% |
| XGBoost | 0.844 ± 0.010 | 77.5% | 53.2% |

**This is close to a tie.** The gap between the models is much smaller than the variation between folds. Random Forest was selected by the rule set in advance, but Logistic Regression would be a reasonable choice where easy explanation matters more.

### 4.2 Test set (1,409 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (selected)** | 75.2% | 52.1% | 78.9% | 0.628 | **0.845** |
| Logistic Regression | 73.3% | 49.8% | 79.4% | 0.612 | 0.842 |
| XGBoost | 75.3% | 52.3% | 77.5% | 0.625 | 0.843 |

![Model comparison](figures/model_comparison.png)

*Figure 2. The three models on the same test set.*

![ROC curves](figures/roc_curves.png)

*Figure 3. ROC curves. All three are well above random guessing and nearly overlap.*

The test scores are close to the cross-validation scores, which suggests the model is not overfitting.

### 4.3 Errors

![Confusion matrix](figures/confusion_matrix.png)

*Figure 4. Confusion matrix for the Random Forest.*

- Of the 374 customers who churned, the model caught **295** and missed **79**.
- It flagged 566 customers in total. **271 of them were false alarms**, so about half of the warnings are wrong.

### 4.4 Precision against recall

![Precision-recall curve](figures/precision_recall_curve.png)

*Figure 5. Precision and recall at every threshold on the test set.*

### 4.5 How confident is the model?

![Probability distribution](figures/probability_distribution.png)

*Figure 6. Predicted probabilities for customers who stayed and customers who churned.*

The groups overlap in the middle. A score near 0.5 means the model is unsure, so it should be read as a level of risk and not as a certainty.

## 5. What the Model Relies On

I shuffled one column at a time in the test set and measured how much ROC-AUC dropped. A bigger drop means the model depends on that column more.

![Feature importance](figures/feature_importance.png)

*Figure 7. Permutation importance for the Random Forest.*

Tenure, contract type and internet service matter most. Columns that carry similar information, such as `tenure`, `tenure_bucket` and `TotalCharges`, share their importance, so each looks smaller than it would alone.

## 6. Did the Simulated Fields Help?

No. Adding the seven columns that come from the simulated data did not improve any model:

| Model | ROC-AUC without | ROC-AUC with |
|---|---|---|
| Random Forest | 0.847 | 0.845 |
| Logistic Regression | 0.846 | 0.845 |
| XGBoost | 0.844 | 0.840 |

This is what should happen, because the values are random. The final model uses only the public columns and the tenure bucket built from them.

## 7. What I Learnt

- Accuracy alone is misleading when one class is much larger.
- A more complex model does not always win. Logistic Regression was almost as good as the two tree-based models.
- Preprocessing belongs inside the pipeline. Otherwise the test score can look better than it should.

---

[Project home](../README.md) | [Previous: Week 2](Week2_Data_Cleaning_Preparation.md) | [Next: Week 4](Week4_Performance_Evaluation_Business_Insights.md)
