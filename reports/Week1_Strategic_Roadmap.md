**STRATEGIC ROADMAP**

**& PROJECT PLAN**

*Predicting and Reducing Customer Churn for a Subscription-Based
Streaming Service*

A Business Analytics Project Roadmap

Prepared using Python (Pandas, NumPy, Scikit-learn, Matplotlib/Seaborn)

Week 1 Deliverable \| Business Analytics Program

August 2026

**1. Introduction**

Subscription-based streaming platforms operate in a highly competitive
market where customer acquisition costs are significant and long-term
profitability depends on retention rather than one-time sign-ups. Even
modest reductions in customer churn --- the rate at which subscribers
cancel their service --- translate into outsized gains in lifetime
value, since retained customers continue to generate recurring revenue
without additional acquisition spend. This project establishes a
strategic roadmap for a Business Analytics initiative that uses
Python-based data analysis and machine learning to help a streaming
service understand, predict, and reduce customer churn.

The roadmap is designed to be read by both business stakeholders and
technical contributors. It defines the problem in business terms,
translates that problem into measurable analytics objectives, identifies
the data required, lays out a phased technical approach, and provides a
realistic timeline and resourcing plan so the project can move from
inception to execution in a controlled, milestone-driven manner.

**1.1 The Business Problem**

The streaming service (referred to throughout this document as "the
Company") has observed a steady increase in voluntary subscription
cancellations over recent quarters. Marketing and customer success teams
currently react to cancellations after they occur, using blanket
win-back offers rather than targeted interventions. Without a
data-driven understanding of who is likely to churn and why, the Company
is unable to prioritize retention spend, personalize outreach, or
address the root causes of dissatisfaction before a customer disengages.

Framed as a business question: "Which customers are most likely to
cancel their subscription in the next billing cycle, and what factors
are driving that risk, so that retention resources can be targeted where
they will have the greatest financial impact?"

**1.2 The Analytics Challenge**

Translating this business question into an analytics challenge requires
the project team to:

-   Consolidate and clean customer, usage, billing, and
    support-interaction data into a single analysis-ready dataset.

-   Engineer features that capture engagement trends, billing behavior,
    content consumption patterns, and customer service history.

-   Build and validate a classification model that estimates the
    probability of churn for each active subscriber.

-   Translate model outputs into interpretable, actionable insights and
    visualizations that non-technical stakeholders can use to design
    retention interventions.

-   Establish a repeatable analytical process so churn scores can be
    refreshed on an ongoing basis rather than produced as a one-off
    exercise.

**2. Objectives and Key Performance Indicators**

Project objectives are structured using a SMART framework (Specific,
Measurable, Achievable, Relevant, Time-bound) and are directly linked to
KPIs that the Company already tracks or can readily instrument, ensuring
the analytics work is evaluated against business outcomes rather than
purely technical metrics.

**2.1 Project Objectives**

1.  Deliver a validated churn-prediction model that identifies at-risk
    subscribers with sufficient lead time (at least 14 days before
    renewal) to allow a retention intervention.

2.  Quantify and rank the top drivers of churn (e.g., price sensitivity,
    content engagement decline, streaming quality issues, customer
    support friction) to inform product and pricing decisions.

3.  Produce a segmented view of the customer base (e.g.,
    high-value/high-risk, low-value/high-risk) so retention budget can
    be allocated efficiently.

4.  Provide an interactive or static reporting artifact (dashboard or
    visualization package) that business stakeholders can use without
    needing to run Python code.

5.  Establish a documented, reproducible analytics pipeline that can be
    re-run on refreshed data on a monthly cadence.

**2.2 Key Performance Indicators**

  -----------------------------------------------------------------------
  **KPI**                **Definition**            **Target**
  ---------------------- ------------------------- ----------------------
  **Model Recall (Churn  Proportion of actual      ≥ 75%
  Class)**               churners correctly        
                         identified by the model   

  **Model Precision      Proportion of predicted   ≥ 60%
  (Churn Class)**        churners who actually     
                         churn                     

  **AUC-ROC**            Overall discriminative    ≥ 0.80
                         power of the churn model  

  **Churn Rate           Monthly voluntary         -15% relative within 2
  Reduction**            cancellation rate after   quarters
                         targeted interventions    

  **Lead Time on Risk    Days between risk flag    ≥ 14 days
  Flag**                 and actual/predicted      
                         renewal date              

  **Retention Campaign   Revenue retained vs. cost ≥ 3:1
  ROI**                  of targeted retention     
                         offers                    
  -----------------------------------------------------------------------

**3. Research and Data Sources**

Because this is a planning and demonstration project, the roadmap relies
on a combination of a publicly available benchmark dataset and simulated
data engineered to mirror the structure of a real streaming platform\'s
internal systems. This hybrid approach allows the technical methodology
to be demonstrated end-to-end without requiring access to proprietary
Company systems during the planning phase, while remaining a realistic
template for the internal data that would ultimately be used in
production.

**3.1 Public Dataset**

The primary public dataset is the "Telco Customer Churn" dataset
(originally released by IBM and widely hosted on Kaggle), which contains
approximately 7,000 customer records with demographic attributes,
account tenure, subscribed services, contract type, billing method, and
a churn label. Although it originates from telecommunications rather
than streaming media, its structure --- recurring billing, service
bundles, tenure, and a binary churn outcome --- closely mirrors a
subscription streaming business and is well suited to prototyping the
modeling pipeline, feature engineering approach, and evaluation
framework before internal data is substituted in.

**3.2 Simulated Streaming-Specific Data**

To capture behaviors unique to a streaming service that are not present
in the public dataset, a simulated dataset will be generated in Python
(using NumPy/Pandas with randomized but realistic distributions) to
represent:

-   Weekly viewing hours and content-genre engagement per subscriber.

-   Device and platform usage (mobile, smart TV, web, tablet).

-   Number of customer support tickets and average resolution time.

-   Streaming quality incidents (buffering events, failed logins).

-   Promotional/discount history and price-plan changes.

**3.3 Justification of Sources**

This combination was selected for three reasons. First, it is
immediately accessible without procurement delays, allowing the
analytics team to begin technical work in Week 1. Second, the public
dataset is a well-documented, commonly used benchmark, which makes the
modeling results verifiable and comparable to established baselines.
Third, simulating the streaming-specific behavioral fields lets the
roadmap demonstrate the full analytical value chain --- including
engagement-based feature engineering that a real streaming company would
rely on --- while clearly flagging which fields would need to be
replaced with governed, internal production data (billing systems, CRM,
and the content-delivery platform\'s event logs) before any model is
deployed against real customers.

**4. Roadmap and Technical Approach**

The project is structured into five sequential phases. Each phase lists
its purpose, the primary Python libraries used, and its key deliverable.
This phased structure allows the team to validate assumptions early (in
exploration) before committing significant effort to modeling and
deployment.

**4.1 Phase 1 --- Data Exploration**

Objective: Understand the structure, quality, and initial patterns in
the combined dataset.

-   Load and profile the dataset (row counts, data types, missing
    values, class balance of churn vs. non-churn).

-   Generate summary statistics and initial visualizations of churn by
    tenure, contract type, and engagement level.

-   Python tools: Pandas (data loading/profiling), NumPy (numerical
    summaries), Matplotlib and Seaborn (exploratory charts),
    ydata-profiling (optional automated EDA report).

**Deliverable: Exploratory Data Analysis (EDA) notebook and summary of
initial findings.**

**4.2 Phase 2 --- Data Cleaning and Preparation**

Objective: Produce an analysis-ready dataset suitable for feature
engineering and modeling.

-   Handle missing values, correct data types, and standardize
    categorical labels.

-   Merge the public dataset with the simulated engagement/support
    fields on a common customer key.

-   Engineer derived features (e.g., engagement trend over trailing 4
    weeks, tenure buckets, support-ticket rate).

-   Encode categorical variables and scale numerical variables as
    required by downstream models.

-   Python tools: Pandas, NumPy, Scikit-learn (preprocessing:
    OneHotEncoder, StandardScaler, train_test_split).

**Deliverable: Cleaned, feature-engineered dataset and a documented data
dictionary.**

**4.3 Phase 3 --- Analytical Modeling**

Objective: Build, tune, and validate a churn-prediction classification
model.

-   Establish a baseline model (Logistic Regression) for
    interpretability and benchmarking.

-   Train and compare candidate models: Random Forest and Gradient
    Boosting (e.g., XGBoost/LightGBM).

-   Address class imbalance using class weighting or SMOTE resampling.

-   Tune hyperparameters via cross-validated grid or randomized search.

-   Evaluate models against the KPIs defined in Section 2.2 (recall,
    precision, AUC-ROC) on a held-out test set.

-   Python tools: Scikit-learn (modeling, cross-validation, metrics),
    XGBoost/LightGBM (gradient boosting), imbalanced-learn (SMOTE), SHAP
    (model interpretability).

**Deliverable: A selected, validated model with a documented performance
report and feature-importance analysis.**

**4.4 Phase 4 --- Visualization and Reporting**

Objective: Translate model outputs into insights that business
stakeholders can act on.

-   Build churn-risk segmentation views (e.g., risk score by customer
    value tier).

-   Visualize top churn drivers using SHAP summary plots and
    partial-dependence style charts.

-   Produce a stakeholder-facing summary deck and/or interactive
    dashboard of at-risk customers.

-   Python tools: Matplotlib, Seaborn, Plotly (interactive charts),
    Streamlit or Dash (optional lightweight dashboard).

**Deliverable: Visualization package and stakeholder-ready churn
insights report.**

**4.5 Phase 5 --- Deployment Planning and Handover**

Objective: Define how the model moves from analysis to a repeatable
operational process.

-   Document a scoring pipeline that can be re-run monthly on refreshed
    data.

-   Define a hand-off process to marketing/customer success for acting
    on risk scores.

-   Outline monitoring approach for model performance drift over time.

-   Python tools: Pandas/Scikit-learn pipeline objects (joblib
    serialization), scheduled script or notebook execution.

**Deliverable: Deployment and monitoring plan, plus a packaged, reusable
scoring script.**

**5. Risk and Mitigation**

Analytics projects of this nature carry recurring categories of risk.
The table below identifies the most significant risks to this project
and the corresponding mitigation strategy.

  -----------------------------------------------------------------------
  **Risk**           **Description**            **Mitigation**
  ------------------ -------------------------- -------------------------
  **Data Quality     Missing values,            Dedicated cleaning phase
  Gaps**             inconsistent labels, or    (Phase 2) with documented
                     duplicate records reduce   validation rules and a
                     model reliability.         data dictionary.

  **Class            Churners typically         Use class weighting,
  Imbalance**        represent a minority       SMOTE resampling, and
                     class, which can bias      recall-focused evaluation
                     models toward predicting   rather than raw accuracy.
                     "no churn."                

  **Proxy-Data       Public/simulated data may  Clearly document proxy
  Limitations**      not fully reflect real     assumptions; plan a
                     subscriber behavior.       validation phase with
                                                real Company data before
                                                production use.

  **Model            A complex model may        Use train/validation/test
  Overfitting**      perform well in training   splits, k-fold
                     but generalize poorly.     cross-validation, and
                                                regularization.

  **Stakeholder      Business teams may not     Prioritize interpretable
  Misalignment**     trust or act on model      models/SHAP explanations
                     outputs if they are not    and a non-technical
                     interpretable.             reporting layer (Phase
                                                4).

  **Model Drift**    Customer behavior changes  Establish a monthly
                     over time, degrading model monitoring and retraining
                     accuracy post-deployment.  cadence as part of Phase
                                                5.

  **Timeline         Analytical work            Time-box modeling
  Slippage**         (especially tuning) can    iterations and use the
                     expand beyond planned      milestone checkpoints in
                     hours.                     Section 6 to trigger
                                                scope review.
  -----------------------------------------------------------------------

**6. Timeline and Milestones**

The project is scoped as a six-week engagement, structured to fit an
approximate 15--20 hours-per-week analyst commitment (part-time
alongside other responsibilities). Each phase maps to specific weeks,
estimated effort in hours, and a concrete deliverable that serves as the
milestone checkpoint.

  ---------------------------------------------------------------------------------
  **Week**    **Phase**       **Key Activities**  **Est.    **Milestone /
                                                  Hours**   Deliverable**
  ----------- --------------- ------------------- --------- -----------------------
  **Week 1**  Planning & Data Define              15        Strategic roadmap (this
              Exploration     problem/KPIs;                 document) + EDA
                              source public and             notebook
                              simulated data;               
                              initial EDA                   

  **Week 2**  Data Cleaning & Merge datasets;     18        Analysis-ready
              Prep            handle missing                dataset + data
                              data; feature                 dictionary
                              engineering;                  
                              encoding/scaling              

  **Week 3**  Modeling        Train/test split;   18        Baseline model with
              (Baseline)      baseline logistic             initial KPI results
                              regression;                   
                              class-imbalance               
                              handling                      

  **Week 4**  Modeling        Train Random        20        Final selected model
              (Advanced)      Forest/XGBoost;               meeting KPI targets
                              hyperparameter                
                              tuning;                       
                              cross-validation              

  **Week 5**  Visualization & SHAP                16        Stakeholder insights
              Reporting       interpretability;             report / dashboard
                              risk segmentation             
                              views; stakeholder            
                              report/dashboard              

  **Week 6**  Deployment      Package scoring     13        Deployment/monitoring
              Planning        pipeline; document            plan + packaged scoring
                              monitoring plan;              script
                              final handover                

  **Total**                                       **100**   
  ---------------------------------------------------------------------------------

**7. Resource Allocation**

**7.1 Roles and Effort**

  -----------------------------------------------------------------------
  **Role**            **Responsibility**        **Est. Allocation**
  ------------------- ------------------------- -------------------------
  **Business/Data     Owns the full roadmap:    \~100 hrs across 6 weeks
  Analyst (Lead)**    data prep, modeling,      
                      visualization, and        
                      reporting                 

  **Business          Validates the problem     \~1--2 hrs/week
  Stakeholder /       framing, KPIs, and        (checkpoints)
  Sponsor**           reviews milestone         
                      deliverables              

  **Subject-Matter    Sanity-checks feature     \~2--3 hrs (Weeks 2 & 5)
  Reviewer            assumptions and           
  (optional)**        interprets                
                      business-domain nuances   
  -----------------------------------------------------------------------

**7.2 Tooling and Environment**

-   Language/Environment: Python 3, Jupyter Notebook / JupyterLab for
    iterative analysis.

-   Core libraries: Pandas, NumPy for data manipulation; Scikit-learn,
    XGBoost/LightGBM for modeling.

-   Visualization: Matplotlib, Seaborn, Plotly; optional Streamlit/Dash
    for a lightweight dashboard.

-   Interpretability: SHAP for feature-importance and explainability.

-   Version control: Git repository for notebooks, scripts, and
    documentation.

-   Compute: Standard laptop/desktop is sufficient; no specialized GPU
    infrastructure required for this dataset size.

**8. Conclusion**

This roadmap connects a clearly defined business problem --- rising
subscriber churn on a streaming platform --- to a structured, six-week
analytics execution plan built on Python\'s data science ecosystem. By
sequencing exploration, cleaning, modeling, visualization, and
deployment planning, and by tying each phase to measurable KPIs and
named deliverables, the plan gives both business and technical
stakeholders a shared, milestone-driven view of how the project will
move from an initial problem statement to a production-ready
churn-scoring capability. The risk register and resourcing plan further
ensure that the project remains realistic and adaptable as it moves from
this planning phase into execution.
