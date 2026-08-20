**PREDICTIVE MODELING**

**AND DATA VISUALIZATION**

Building and Evaluating a Churn Prediction Model

*Customer Churn Analytics Project -- Streaming Subscription Service*

Built with Python --- Scikit-learn, XGBoost, Matplotlib, and Seaborn

Week 3 Deliverable \| Business Analytics Program

August 2026

**1. Problem Framing**

With a clean dataset in hand from Week 2, this week is about turning
that data into an actual prediction. The business question hasn\'t
changed since the roadmap: which subscribers are likely to cancel, and
soon enough that someone can do something about it. What\'s new this
week is deciding exactly how to frame that question as a machine
learning problem, and then building, testing, and comparing models that
answer it.

**1.1 Regression or Classification?**

Churn is naturally a yes/no outcome --- a customer either cancels within
the prediction window or they don\'t --- so this is a binary
classification problem, not a regression one. I did consider whether a
regression approach made sense for a related question, like predicting
the number of days until a customer cancels (a survival-analysis style
problem), but that adds real complexity without a clear business payoff
at this stage. The Company mainly needs a risk score and a yes/no signal
it can act on, so classification is the more direct fit for now.

The target variable is the Churn column from the cleaned dataset (1 =
churned, 0 = stayed), and the model output I care about most isn\'t just
the 0/1 prediction --- it\'s the predicted probability of churn for each
customer, since that\'s what lets the business rank subscribers by risk
rather than treating everyone above an arbitrary cutoff the same way.

**1.2 Candidate Models**

I trained and compared three models rather than committing to one
upfront, since each makes different tradeoffs between interpretability
and raw predictive power:

-   Logistic Regression --- a simple, interpretable baseline.
    Coefficients are easy to explain to non-technical stakeholders.

-   Random Forest --- an ensemble of decision trees that can pick up
    non-linear relationships the baseline might miss.

-   XGBoost --- a gradient-boosted tree model, generally strong on
    tabular data like this and a common choice in churn-prediction work.

**2. Model Development**

**2.1 Feature Selection**

The feature set carries over from the Week 2 pipeline: tenure, contract
type, monthly charges, support ticket count, weekly viewing hours,
buffering events, discount status, payment method, and primary device.
Categorical fields were one-hot encoded, and I dropped the first
category of each to avoid redundant columns (the classic dummy variable
trap). I didn\'t run a separate feature-selection algorithm on top of
this, mainly because the feature set is already small and each column
has a clear business rationale for being there --- removing one would
mean losing a signal the Company actually cares about, not just trimming
noise.

**2.2 Train/Test Split and Validation Strategy**

The data was split 80/20 into training and test sets, stratified on the
churn label so both sets keep the same roughly 30% churn rate as the
full dataset. On top of that single split, I ran 5-fold stratified
cross-validation on the training set for the final chosen model, which
gives a more reliable sense of how it performs across different slices
of the data rather than relying on one lucky (or unlucky) split.

> from sklearn.model_selection import train_test_split, StratifiedKFold,
> cross_val_score
>
> X_train, X_test, y_train, y_test = train_test_split(
>
> X, y, test_size=0.2, random_state=42, stratify=y
>
> )
>
> cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
>
> cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
> scoring=\'recall\')
>
> print(cv_scores.mean(), cv_scores.std())

*Stratified train/test split, followed by 5-fold cross-validation scored
on recall.*

**2.3 Handling Class Imbalance**

Churners make up roughly 30% of the dataset, which isn\'t extreme but is
enough to bias a model toward predicting "no churn" by default. Rather
than resampling the data with something like SMOTE at this stage, I used
each model\'s built-in class-weighting option, which penalizes mistakes
on the minority (churn) class more heavily during training. This keeps
the training data itself untouched, which I preferred for a first pass
--- SMOTE is still worth testing later if recall needs a further push.

> from sklearn.linear_model import LogisticRegression
>
> from sklearn.ensemble import RandomForestClassifier
>
> from xgboost import XGBClassifier
>
> log_reg = LogisticRegression(max_iter=1000, class_weight=\'balanced\',
> random_state=42)
>
> rf = RandomForestClassifier(
>
> n_estimators=300, max_depth=8, min_samples_leaf=15,
>
> class_weight=\'balanced\', random_state=42, n_jobs=-1
>
> )
>
> xgb = XGBClassifier(
>
> n_estimators=300, max_depth=4, learning_rate=0.05,
>
> subsample=0.8, colsample_bytree=0.8,
>
> scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
>
> eval_metric=\'logloss\', random_state=42
>
> )

*All three models trained with class weighting to correct for the
imbalance in the churn label.*

**2.4 Feature Scaling**

Numeric features were standardized for the Logistic Regression model,
since it\'s sensitive to the scale of its inputs, but left unscaled for
the two tree-based models, which split on raw feature values and don\'t
need it. Keeping this distinction meant maintaining two versions of the
feature set (scaled and unscaled) side by side in the pipeline, but
it\'s a small price for giving each model the input format it actually
performs best with.

**3. Evaluation**

Accuracy alone is a poor way to judge a churn model --- if only 30% of
customers churn, a model that predicts "no churn" for everyone would
still be 70% accurate while being completely useless. So the evaluation
here leans on a wider set of metrics, with recall weighted as the most
business-relevant one.

  -----------------------------------------------------------------------
  **Metric**             **Why It Matters Here**
  ---------------------- ------------------------------------------------
  **Recall**             Of the customers who actually churn, how many
                         did the model catch? Missing a real churner (a
                         false negative) means a lost customer the
                         Company never got the chance to retain --- this
                         is the metric prioritized above the others.

  **Precision**          Of the customers flagged as at-risk, how many
                         actually churn? Low precision means wasted
                         retention spend on customers who were never
                         going to leave.

  **F1 Score**           A balance point between precision and recall,
                         useful as a single number for quick model
                         comparison.

  **ROC-AUC**            Measures how well the model ranks churners above
                         non-churners across all thresholds, not just the
                         default 0.5 cutoff --- useful since the Company
                         may want to adjust the risk threshold later.

  **Accuracy**           Reported for completeness, but not used to pick
                         the winning model, for the reason explained
                         above.
  -----------------------------------------------------------------------

**3.1 Model Comparison Results**

All three models were trained on the same split and evaluated on the
same held-out test set. The results below are from this run of the
pipeline; exact numbers will shift slightly on synthetic data with a
different random seed, but the pattern --- Logistic Regression coming
out ahead on recall and ROC-AUC --- held up consistently.

  ----------------------------------------------------------------------------------------
  **Model**           **Accuracy**   **Precision**   **Recall**   **F1**     **ROC-AUC**
  ------------------- -------------- --------------- ------------ ---------- -------------
  **Logistic          0.639          0.455           **0.667**    0.541      **0.702**
  Regression**                                                               

  **Random Forest**   0.640          0.453           0.620        0.523      0.683

  **XGBoost**         0.628          0.440           0.624        0.516      0.677
  ----------------------------------------------------------------------------------------

![](media/984cc24fad54bce28304991d56dadf74c1c85d59.png){width="5.833333333333333in"
height="3.40625in"}

*Figure 1. Head-to-head comparison of all three models across every
evaluation metric.*

Logistic Regression came out on top on the two metrics that matter most
for this use case --- recall and ROC-AUC --- despite being the simplest
of the three models. That\'s a bit counter to the usual assumption that
a more complex model automatically does better; on a dataset this size,
with a moderate number of fairly linear relationships (contract type and
tenure being the dominant drivers), the added flexibility of Random
Forest and XGBoost didn\'t translate into a real advantage, and it cost
some interpretability in exchange for nothing. I selected Logistic
Regression as the model going forward for this stage, while keeping the
tree-based versions documented here in case a future iteration with more
data or richer features tips the balance the other way.

**3.2 Cross-Validation Results**

Five-fold cross-validation on the training set gave a mean recall of
0.656 with a standard deviation of about 0.049 across folds. That spread
is small enough to trust the single test-set number isn\'t a fluke,
though it also shows the model\'s recall does move around somewhat
depending on which customers land in each fold --- something to keep an
eye on as more data becomes available.

![](media/58a7b129ba96d08067c745f5bf59a2e705bd4936.png){width="4.583333333333333in"
height="3.6979166666666665in"}

*Figure 2. ROC curves for all three models, plotted against the diagonal
random-guess baseline.*

**3.3 Confusion Matrix and Error Analysis**

Looking at the confusion matrix for the chosen model on the test set: of
the 255 customers who actually churned, the model correctly flagged 170
of them (recall of about 67%), while missing 85. Of the 545 who stayed,
it correctly identified 341 and incorrectly flagged 204 as at-risk. That
precision-recall tradeoff is a deliberate one --- given the choice,
it\'s cheaper for the Company to send a retention offer to someone who
wasn\'t going to leave than to say nothing to someone who was.

![](media/f7820127ded9fd94862b510e81b83decf09afc05.png){width="3.5416666666666665in"
height="3.1145833333333335in"}

*Figure 3. Confusion matrix for the selected model on the held-out test
set.*

![](media/e4f70afdcaf1db8b298d53b08ef304f3118e8fd6.png){width="4.583333333333333in"
height="3.3958333333333335in"}

*Figure 4. Precision-recall curve, showing how the tradeoff shifts as
the decision threshold moves.*

**4. Data Visualization**

A model\'s predictions only matter if the people making retention
decisions can actually understand and trust them. This section covers
the visualizations built to communicate the model\'s behavior and its
business implications, using Matplotlib and Seaborn.

**4.1 Visualization Plan**

-   Model comparison bar chart --- lets stakeholders see at a glance why
    one model was chosen over the others, across every metric at once
    rather than a single number.

-   ROC curve --- shows overall ranking quality and gives a visual sense
    of how much better each model is than random guessing.

-   Confusion matrix --- translates abstract metrics into concrete
    counts of customers: how many were caught, how many were missed.

-   Precision-recall curve --- useful for a follow-up conversation with
    the business about where to set the risk threshold, since that
    choice trades off outreach cost against missed churners.

-   Predicted probability distribution --- shows how cleanly the model
    separates churners from non-churners, and where the overlap (and
    therefore the model\'s uncertainty) sits.

-   Feature importance chart --- answers the "why" question stakeholders
    always ask after seeing a prediction: what\'s actually driving these
    risk scores?

-   Churn rate by contract type --- a simple, business-friendly chart
    that doesn\'t require understanding the model at all, useful as an
    opening visual in a stakeholder presentation.

**4.2 Probability Distribution**

This chart plots the model\'s predicted churn probability for every
customer in the test set, split by what actually happened to them. A
perfect model would show two completely separate humps --- one near 0
for customers who stayed, one near 1 for those who churned. In practice
there\'s real overlap around the middle of the range, which is expected
and honestly useful to show stakeholders: it\'s a visual reminder that a
probability score is a degree of risk, not a certainty, and that some
customers will always sit in a genuinely ambiguous zone.

![](media/d1dda092e0aeed708e904b091f32485446649c1a.png){width="5.416666666666667in"
height="3.3645833333333335in"}

*Figure 5. Predicted churn probability for test-set customers, split by
their actual outcome.*

**4.3 Feature Importance**

For the Logistic Regression model, "importance" here means the absolute
value of each feature\'s coefficient after scaling, which reflects how
much that feature moves the predicted log-odds of churn. Contract type
dominates by a wide margin --- being on a two-year contract is the
single strongest signal that a customer will stay, which lines up with
how subscription businesses generally work and gives some confidence
that the model has learned something real rather than noise.

![](media/838c45ed78ee6faa63dc9154e5f9de00994fcfd9.png){width="5.416666666666667in"
height="3.8020833333333335in"}

*Figure 6. Top 10 features ranked by their influence on the model\'s
churn prediction.*

**4.4 Business-Facing View: Churn by Contract Type**

Not every visualization needs to come from the model directly. This
chart is a straightforward look at the raw churn rate by contract type,
and it tells much of the same story as the feature importance chart, but
in a form that needs no explanation of how the model works at all ---
which makes it a natural chart to lead with when presenting to
non-technical stakeholders.

![](media/bdcc1c1e9d6372ddd741c71745ff44b4cfeb9ffb.png){width="4.583333333333333in"
height="3.1041666666666665in"}

*Figure 7. Observed churn rate broken out by contract type, calculated
directly from the data.*

**5. Documentation of Code and Rationale**

The full pipeline --- from raw features through to the saved charts ---
runs as a single script that mirrors the structure of this report:
prepare features, train all three models, evaluate them side by side,
then generate the visualizations for whichever model wins. Keeping
training and evaluation in one place made it much easier to make sure
every chart and table in this report reflects the same run of the model,
rather than numbers drifting apart across separate scripts.

> from sklearn.metrics import (
>
> accuracy_score, precision_score, recall_score,
>
> f1_score, roc_auc_score, confusion_matrix
>
> )
>
> results = \[\]
>
> for name, model in models.items():
>
> preds = model.predict(X_test)
>
> proba = model.predict_proba(X_test)\[:, 1\]
>
> results.append({
>
> \'model\': name,
>
> \'accuracy\': accuracy_score(y_test, preds),
>
> \'precision\': precision_score(y_test, preds),
>
> \'recall\': recall_score(y_test, preds),
>
> \'f1\': f1_score(y_test, preds),
>
> \'roc_auc\': roc_auc_score(y_test, proba),
>
> })
>
> results_df = pd.DataFrame(results).sort_values(\'roc_auc\',
> ascending=False)

*The core evaluation loop --- every model is scored the same way, on the
same test set, so the comparison in Section 3.1 is fair.*

One decision worth calling out explicitly: I sorted and selected the
"best" model by ROC-AUC rather than accuracy, precisely because accuracy
would have picked between three very similar-looking numbers without
reflecting what the business actually needs from this model. Anyone
re-running this pipeline on updated data should keep that same priority
order --- recall and ROC-AUC first, accuracy last --- unless the
business priorities themselves change.

**6. Conclusion**

This week\'s work moved the project from a clean dataset to an actual
working prediction: a Logistic Regression model that correctly
identifies about two-thirds of customers who go on to churn, built and
validated with a process that should hold up when the real Company data
eventually replaces the simulated fields. The visualizations built
alongside it are meant to do double duty --- they justify the modeling
choices technically, and they give the business team something concrete
to look at when deciding how to act on the risk scores. The next step is
connecting these predictions to an actual retention workflow, which is
where the project picks up next.
