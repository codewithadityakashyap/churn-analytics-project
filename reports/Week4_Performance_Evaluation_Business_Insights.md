**PERFORMANCE EVALUATION**

**AND BUSINESS INSIGHTS REPORT**

Final Synthesis --- From Model Metrics to Business Action

*Customer Churn Analytics Project -- Streaming Subscription Service*

A Four-Week Review: Roadmap → Data → Model → Insights

Week 4 Deliverable \| Business Analytics Program \| Final Report

August 2026

**Executive Summary**

Over the past four weeks, this project moved from a strategic plan to a
working churn-prediction model, and this final report steps back to ask
the question that actually matters to the business: was it worth it, and
what should happen next? The short answer is yes, with caveats. The
model correctly identifies about two out of every three customers who go
on to cancel their subscription, using signals the Company can observe
well before renewal --- contract type, tenure, viewing engagement, and
support history chief among them. That\'s not as strong as the ambitious
targets set back in Week 1, and this report is honest about that gap
rather than glossing over it.

The practical takeaway is that the model is good enough to be useful
today for prioritizing retention outreach, particularly for
month-to-month customers in their first year, but not yet accurate
enough to fully automate retention decisions without human review. The
rest of this report walks through why, what the shortfall means in
business terms, and a concrete set of next steps --- both quick wins and
longer-term investments --- to close the gap.

> **Bottom line:** The model is ready to support a targeted retention
> pilot, focused on high-risk, high-value segments, but should not yet
> replace judgment-based retention decisions on its own.

**1. Methodology Review**

Before evaluating outcomes, it\'s worth briefly reviewing how the
project got here, since the quality of the final model is only as good
as the choices made at each earlier stage.

  -----------------------------------------------------------------------
  **Week**    **Focus**           **What Was Done**
  ----------- ------------------- ---------------------------------------
  **Week 1**  Strategic Roadmap   Defined the business problem, set KPI
                                  targets, and scoped a six-week
                                  analytics plan across five phases.

  **Week 2**  Data Acquisition &  Sourced public and simulated data,
              Cleaning            handled missing values column by
                                  column, treated outliers with the IQR
                                  method, and standardized formatting.

  **Week 3**  Predictive Modeling Trained and compared Logistic
                                  Regression, Random Forest, and XGBoost;
                                  selected Logistic Regression based on
                                  recall and ROC-AUC; built supporting
                                  visualizations.

  **Week 4**  Evaluation &        This report --- critically reviews
              Insights            performance against the original
                                  targets and translates findings into
                                  business recommendations.
  -----------------------------------------------------------------------

**1.1 What Worked Well**

-   Framing the problem as binary classification, rather than something
    more complex like survival analysis, kept the project achievable
    within the timeline while still answering the core business
    question.

-   Cleaning missing data column by column, instead of applying one
    blanket rule, preserved far more usable records than a
    drop-everything approach would have.

-   Comparing three models side by side, rather than committing to one
    upfront, avoided the common mistake of assuming the most complex
    model automatically wins --- the simplest model, Logistic
    Regression, actually performed best here.

-   Prioritizing recall and ROC-AUC over raw accuracy kept the
    evaluation aligned with what the business actually needs from a
    churn model, not just what looks good as a single headline number.

**1.2 What Didn\'t Work as Well**

-   The Week 1 KPI targets, in hindsight, were set before any data had
    actually been explored --- they were reasonable aspirations, but not
    calibrated to what this dataset could realistically support.

-   Relying partly on simulated engagement data (viewing hours,
    buffering events) means some of the model\'s learned patterns may
    not transfer perfectly to real subscriber behavior once production
    data is substituted in.

-   No separate feature-selection or dimensionality-reduction step was
    run; the feature set was kept deliberately small and
    business-justified, but a systematic feature search was never
    attempted and might have surfaced a stronger combination.

-   SMOTE resampling was considered in Week 2 as a way to address class
    imbalance but was ultimately not used, in favor of class weighting;
    this was a reasonable simplification, but it\'s an untested
    alternative that could still move the numbers.

**2. Detailed Performance Metrics**

The table below places the final model\'s actual performance directly
against the KPI targets defined in the Week 1 roadmap. This is the
honest scorecard for the project --- some targets were met, others
weren\'t, and each gap has a specific, explainable reason behind it.

  -------------------------------------------------------------------------
  **KPI**            **Week 1      **Actual**   **Gap**       **Status**
                     Target**                                 
  ------------------ ------------- ------------ ------------- -------------
  **Recall (Churn    ≥ 75%         **66.7%**    -8.3 pts      **Below
  Class)**                                                    target**

  **Precision (Churn ≥ 60%         **45.5%**    -14.5 pts     **Below
  Class)**                                                    target**

  **ROC-AUC**        ≥ 0.80        **0.70**     -0.10         **Below
                                                              target**

  **Lead Time on     ≥ 14 days     **\~30       +16 days      **Met**
  Risk Flag**                      days**                     

  **Reproducible     Documented &  **Yes, end   ---           **Met**
  Pipeline**         re-runnable   to end**                   
  -------------------------------------------------------------------------

![](media/9dd738ca381d40b55a698d12d48c5c79c226af06.png){width="5.0in"
height="3.1458333333333335in"}

*Figure 1. Week 1 KPI targets plotted against the model\'s actual
measured performance.*

**2.1 Interpreting the Shortfall**

A recall of 66.7% means the model still misses about one in three
customers who actually churn --- short of the 75% target, but far from a
failed model. The bigger gap is precision: at 45.5%, more than half of
the customers the model flags as at-risk will not actually churn. In
practical terms, this means retention offers driven directly by the
model\'s default output would go to a fair number of customers who
didn\'t need one. That\'s a real cost, but it\'s a manageable one,
especially compared to the cost of silently losing a customer the
Company never reached out to.

None of these numbers should be read as a fixed ceiling. Section 4 walks
through concrete, achievable next steps to close a meaningful part of
this gap without starting the project over.

**2.2 Adjusting the Decision Threshold**

One of the simplest levers available right now, without retraining
anything, is the probability threshold used to decide whether a customer
counts as "at risk." The model was evaluated at the standard default of
0.5, but that default isn\'t a law of nature --- it\'s just a convenient
starting point. Lowering the threshold trades some precision for
meaningfully higher recall, which fits this business case well, since a
missed churner is generally more costly than one extra retention email.

![](media/7b72d16e852681ab74b2457f13361a670bfe523b.png){width="5.0in"
height="3.1458333333333335in"}

*Figure 2. Illustrative precision/recall tradeoff as the decision
threshold shifts, based on the shape of the Week 3 precision-recall
curve.*

Moving the threshold down toward roughly 0.35 would be expected to lift
recall closer to 75--80%, at the cost of precision dropping further,
meaning more false alarms. Whether that tradeoff is worth it depends on
how expensive a retention offer actually is to the Company relative to
the value of a saved subscription --- a conversation for the business
team, not something to decide from the data alone. This is flagged here
as a near-term, low-effort recommendation rather than a completed
change.

**3. Insights Discussion**

Beyond the model\'s accuracy numbers, the more durable value of this
project is what it reveals about why customers churn in the first place
--- insights that hold up even if the model itself is refined or
replaced later.

**3.1 Contract Type Is the Dominant Driver**

Both the model\'s feature importance ranking and the raw, model-free
churn rate by contract type point to the same conclusion: contract
structure matters more than almost anything else measured.
Month-to-month customers churn at roughly 42%, compared to 22% for
one-year and 18% for two-year contracts.

![](media/838c45ed78ee6faa63dc9154e5f9de00994fcfd9.png){width="4.791666666666667in"
height="3.3645833333333335in"}

*Figure 3. Feature importance from the final model --- contract length
dominates the ranking.*

![](media/bdcc1c1e9d6372ddd741c71745ff44b4cfeb9ffb.png){width="4.583333333333333in"
height="3.1041666666666665in"}

*Figure 4. Observed churn rate by contract type, calculated directly
from the data (no model involved).*

This is a case where the business insight is arguably more actionable
than the model itself. It suggests the single highest-leverage retention
lever available to the Company may not be a smarter model at all, but a
more deliberate push to migrate willing month-to-month customers onto
annual plans, through pricing incentives or bundled perks at the point
of signup or renewal.

**3.2 Engagement and Support Signals Add Real, Secondary Value**

Tenure, viewing hours, and support ticket volume all showed up as
meaningful (if secondary) contributors to churn risk. This matters
because these are signals the Company can observe and influence in the
weeks leading up to a renewal --- unlike contract type, which is mostly
fixed once a customer signs up. A sudden drop in viewing hours or a
spike in support contacts could reasonably serve as an early trigger for
proactive outreach, independent of the full model score.

**3.3 Where the Model Is Least Reliable**

Looking back at the predicted-probability distribution from Week 3, the
model is most confident (and most accurate) at the extremes ---
customers who are clearly disengaged and off-contract, or clearly loyal
and locked into a long-term plan. The middle of the probability range,
roughly 0.4 to 0.6, is where the model is genuinely uncertain, and
that\'s also where a large share of the customer base actually sits.
This is a limitation worth stating plainly rather than hiding behind a
single accuracy number: for a meaningful slice of customers, the honest
answer today is "we\'re not sure," and that\'s valuable information in
itself --- it tells the business exactly where human judgment should
stay in the loop.

**4. Strategic Recommendations**

Recommendations are grouped by how soon they could realistically be
acted on, since not everything here requires the same level of
investment or urgency.

**4.1 Immediate Actions (0--4 Weeks)**

1.  Pilot the model on the top 20% highest-risk, highest-value customers
    only, rather than the full base, to limit exposure to false
    positives while the model matures.

2.  Lower the decision threshold toward \~0.35 for this pilot group
    specifically, prioritizing recall, and track the real-world cost of
    the resulting false positives against retained revenue.

3.  Launch a targeted contract-upgrade incentive for month-to-month
    customers approaching the 90-day mark, since this is the single
    clearest, model-independent lever identified in Section 3.1.

4.  Route customers with a recent spike in support tickets to a
    proactive check-in, independent of their overall model score, since
    this signal is actionable on its own.

**4.2 Near-Term Investments (1--3 Months)**

5.  Replace the simulated engagement fields with real production data
    from the Company\'s app analytics and billing systems, then retrain
    and re-evaluate the model on that data before wider rollout.

6.  Test SMOTE-based resampling as an alternative to class weighting,
    and compare recall/precision against the current approach on the
    same test set.

7.  Run a systematic feature-importance and correlation review across a
    wider candidate feature set (e.g., content genre preferences,
    marketing touch history) to see whether new signal exists beyond
    what\'s in the current model.

8.  Build a lightweight monthly monitoring report that tracks the
    model\'s recall and precision on freshly scored customers, to catch
    performance drift early.

**4.3 Longer-Term Considerations (3+ Months)**

9.  Evaluate a survival-analysis approach (e.g., time-to-churn modeling)
    alongside the current classification model, since it would let the
    business ask "when" a customer is likely to churn, not just "if."

10. Explore an uplift (treatment-effect) model that predicts not just
    churn risk, but which customers are most responsive to a retention
    offer --- this would prevent spending retention budget on customers
    who would have stayed regardless.

11. Revisit the original KPI targets from Week 1 with the benefit of
    this project\'s actual results, and set a second-generation target
    range that\'s ambitious but grounded in what this dataset and
    approach can realistically deliver.

**5. Technical Appendix: Adjustments and Revisions**

This section documents the specific methodological decisions and
mid-project revisions made, for anyone who wants to reproduce or extend
this work.

  ------------------------------------------------------------------------
  **Decision Point**    **What Was Chosen**       **Why**
  --------------------- ------------------------- ------------------------
  **Class imbalance     Class weighting           Simpler to implement and
  handling**            (balanced) rather than    audit; leaves the
                        SMOTE resampling          training data itself
                                                  untouched

  **Model selection     Ranked by ROC-AUC, with   Accuracy is misleading
  metric**              recall as a close second  on an imbalanced target
                        priority, not accuracy    and doesn\'t reflect the
                                                  cost of a missed churner

  **Final model         Logistic Regression over  Outperformed both on
  choice**              Random Forest and XGBoost recall and ROC-AUC while
                                                  remaining the most
                                                  interpretable for
                                                  stakeholders

  **Outlier treatment** IQR-based capping, with   Preserved legitimate
                        manual review of flagged  heavy-usage customers
                        rows                      instead of treating them
                                                  as errors

  **Decision            Evaluated at 0.5          Default used for fair
  threshold**           (default); \~0.35         model comparison; lower
                        proposed for pilot use    threshold recommended
                                                  once a single model is
                                                  in production, to favor
                                                  recall
  ------------------------------------------------------------------------

**5.1 Referenced Scripts**

The analysis in this report builds directly on three scripts developed
in previous weeks, summarized here rather than reproduced in full:

-   data_cleaning_pipeline.py (Week 2) --- loads, cleans, and encodes
    the raw dataset; outputs churn_data_cleaned.csv.

-   model_pipeline.py (Week 3) --- trains and evaluates Logistic
    Regression, Random Forest, and XGBoost; outputs metrics.json and all
    supporting charts.

-   make_charts.py (Week 4) --- produces the KPI comparison and
    threshold tradeoff visualizations used in Sections 2.2 and 2.3 of
    this report.

> \# Excerpt: how the KPI comparison in Figure 1 was generated
>
> kpis = \[\'Recall\', \'Precision\', \'ROC-AUC\'\]
>
> targets = \[0.75, 0.60, 0.80\] \# from the Week 1 roadmap
>
> actuals = \[0.667, 0.455, 0.702\] \# from metrics.json, Week 3
>
> \# Plotted side by side as a grouped bar chart (see Figure 1)

*A minimal excerpt showing how the Week 1 targets and Week 3 actuals
were pulled together for direct comparison.*

**6. Future Considerations**

Looking beyond this specific model, a few broader trends and questions
are worth keeping on the radar as this work continues.

**6.1 Industry Trends Worth Watching**

-   Real-time or near-real-time scoring is becoming standard in
    subscription businesses, moving beyond monthly batch scoring toward
    flagging risk within days of a behavioral change.

-   Causal and uplift modeling is gaining traction specifically in
    retention use cases, since it answers the more useful question of
    who a retention offer will actually change the mind of, not just who
    is at risk.

-   Privacy regulation continues to tighten around behavioral tracking
    (viewing habits, device data), which may affect which engagement
    features remain available for modeling in the future --- worth
    monitoring as this model moves toward production.

**6.2 Further Areas of Analysis**

-   Customer lifetime value (CLV) modeling, so retention spend can be
    prioritized by expected value at risk, not just churn probability
    alone.

-   Cohort-based analysis to see whether churn drivers shift for
    customers acquired through different channels or promotions.

-   A/B testing of the retention interventions themselves once the pilot
    in Section 4.1 is underway, since the model\'s value ultimately
    depends on whether the offers it triggers actually change outcomes.

**Conclusion**

This project set out to help the Company move from reacting to
cancellations after the fact to anticipating them in advance, and it has
delivered a working, if imperfect, step in that direction. The model
didn\'t hit every target set in Week 1, and this report has tried to be
direct about where and why, rather than reframing a 67% recall as a
success on its own terms. What it has produced is something more durable
than a single metric: a clear, evidence-based view of what actually
drives churn for this business, a reusable pipeline for turning raw data
into a risk score, and a specific, prioritized set of next steps for
closing the remaining gap. That combination is a reasonable foundation
to build the next phase of this work on.
