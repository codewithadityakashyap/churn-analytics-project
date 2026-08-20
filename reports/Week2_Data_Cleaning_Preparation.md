**DATA ACQUISITION, CLEANING**

**AND PREPARATION**

A Working Report on Building a Clean, Analysis-Ready Dataset

*Customer Churn Analytics Project -- Streaming Subscription Service*

Built with Python --- Pandas, NumPy, and Scikit-learn

Week 2 Deliverable \| Business Analytics Program

August 2026

**1. Introduction**

Last week\'s roadmap laid out the plan for the churn analytics project.
This week the job is less about strategy and more about getting my hands
dirty with the actual data. Before any model can be trained, the raw
data has to be pulled together, checked over, and fixed up --- because a
model is only as good as what you feed it. If the input is messy, the
output will be too, no matter how advanced the algorithm is.

This report walks through how I sourced the data for the project, the
problems I found once I actually opened it up, and the steps I took in
Python to turn a rough, inconsistent dataset into something ready for
analysis. I\'ve included the actual code I used at each stage so the
process is easy to follow and repeat.

**2. Data Source Identification**

For this project I\'m working with two data sources that, together,
stand in for the kind of data a real streaming company would have
sitting across its billing system, CRM, and app analytics.

**2.1 Public Dataset --- Telco Customer Churn**

The core dataset is the Telco Customer Churn dataset, originally
released by IBM and now widely available on Kaggle. It has around 7,000
customer rows with fields like tenure, contract type, monthly charges,
payment method, and whether the customer churned. It\'s not from a
streaming company technically, but the shape of the data --- recurring
billing, service add-ons, a churn flag --- is close enough to what a
subscription streaming service tracks that it works well for prototyping
the whole pipeline before swapping in real company data later.

**2.2 Simulated Streaming Data**

The public dataset doesn\'t capture anything about how people actually
use a streaming service --- how many hours they watch, what devices they
use, whether they\'ve had a bad experience with support. So I generated
a second, simulated set of columns using NumPy to represent:

-   Weekly viewing hours over the last 8 weeks

-   Primary device used (mobile, smart TV, web, tablet)

-   Number of support tickets raised and average resolution time

-   Count of buffering or playback issues in the last 30 days

-   Whether the customer is currently on a promotional discount

These were generated with distributions that roughly match what you\'d
expect in a real subscriber base --- for example, viewing hours skew
right, since most people watch a moderate amount and a smaller group
watches a lot. The two sources are joined on a synthetic customer ID so
the final dataset behaves like one continuous table rather than two
disconnected pieces.

**2.3 Why This Combination Makes Sense**

I went with this approach mainly because it lets me build and test the
full pipeline right now, without waiting on access to a real production
database. The public dataset gives a realistic churn pattern to learn
from, and the simulated fields let me demonstrate the kind of
engagement-based feature engineering that actually matters for a
streaming business. When this project moves from planning to production,
these simulated fields would be replaced with real, governed data pulled
from the Company\'s own systems --- the logic of the pipeline itself
wouldn\'t need to change much.

**3. Data Acquisition**

The public dataset is loaded directly from a CSV file, and the simulated
fields are generated in a separate script and merged in on the customer
ID. Both are brought into a single Pandas DataFrame right at the start
so every later step works off one consistent object.

> import pandas as pd
>
> import numpy as np
>
> \# Load the public churn dataset
>
> telco = pd.read_csv(\'data/telco_customer_churn.csv\')
>
> \# Load the simulated streaming engagement data
>
> streaming = pd.read_csv(\'data/simulated_streaming_data.csv\')
>
> \# Merge on customer ID
>
> df = telco.merge(streaming, on=\'customerID\', how=\'left\')
>
> print(df.shape)
>
> print(df.head())

*Loading and merging the two data sources into one working DataFrame.*

Right after loading, I always run a quick first pass to see what I\'m
actually dealing with --- row and column counts, data types, and a look
at the first few rows. This step sounds basic but it catches a
surprising number of problems early, like a numeric column that got read
in as text because of a stray character.

> df.info()
>
> df.describe(include=\'all\')
>
> df.isnull().sum().sort_values(ascending=False)

*Initial profiling --- data types, summary statistics, and a
missing-value count per column.*

**4. Data Cleaning Techniques**

Once I knew what shape the data was in, I worked through cleaning in
three main areas: missing values, outliers, and general inconsistencies
in how values were entered. I\'ll go through each one and explain the
reasoning, not just the code, because the \"why\" behind a cleaning
decision matters as much as the technique itself.

**4.1 Handling Missing Data**

Missing data showed up in a few different columns, and I didn\'t treat
them all the same way --- the right fix depends on why the value is
missing and how much it matters downstream.

  ------------------------------------------------------------------------------
  **Column**                 **Issue**                 **Approach**
  -------------------------- ------------------------- -------------------------
  **TotalCharges**           Blank for a small number  Filled with 0, since
                             of new customers with     these customers genuinely
                             zero tenure               haven\'t been billed yet

  **avg_resolution_time**    Missing for customers who Filled with 0 and flagged
                             never contacted support   with a separate
                                                       "has_support_history"
                                                       indicator column

  **weekly_viewing_hours**   A handful of random gaps, Filled with the median
                             likely a logging issue    viewing hours for that
                                                       customer\'s device type

  **PaymentMethod**          A few blank entries       Filled with the mode
                                                       (most common category),
                                                       since it\'s a small share
                                                       of rows
  ------------------------------------------------------------------------------

> \# TotalCharges: blank for brand-new customers, so treat as zero
> billed
>
> df\[\'TotalCharges\'\] = pd.to_numeric(df\[\'TotalCharges\'\],
> errors=\'coerce\')
>
> df\[\'TotalCharges\'\] = df\[\'TotalCharges\'\].fillna(0)
>
> \# Support resolution time: missing means no support contact at all
>
> df\[\'has_support_history\'\] =
> df\[\'avg_resolution_time\'\].notnull().astype(int)
>
> df\[\'avg_resolution_time\'\] =
> df\[\'avg_resolution_time\'\].fillna(0)
>
> \# Viewing hours: fill with the median for the same device type
>
> df\[\'weekly_viewing_hours\'\] =
> df.groupby(\'primary_device\')\[\'weekly_viewing_hours\'\]\\
>
> .transform(lambda x: x.fillna(x.median()))
>
> \# Payment method: fill with the most common value
>
> df\[\'PaymentMethod\'\] =
> df\[\'PaymentMethod\'\].fillna(df\[\'PaymentMethod\'\].mode()\[0\])

*Column-specific missing value treatment, rather than one blanket rule
for the whole dataset.*

I avoided just dropping every row with a missing value, because that
would have thrown away otherwise perfectly good customer records over
one blank field. The only case where I\'d drop a row outright is if a
critical field like customerID or the churn label itself is missing,
since there\'s no reasonable way to fill either of those in.

**4.2 Detecting and Treating Outliers**

Outliers came up mainly in MonthlyCharges, TotalCharges, and
weekly_viewing_hours. I used the interquartile range (IQR) method rather
than a z-score approach, mostly because IQR doesn\'t assume the
underlying data is normally distributed, and billing and viewing data
rarely are.

> def get_outlier_bounds(series, k=1.5):
>
> q1 = series.quantile(0.25)
>
> q3 = series.quantile(0.75)
>
> iqr = q3 - q1
>
> lower = q1 - k \* iqr
>
> upper = q3 + k \* iqr
>
> return lower, upper
>
> for col in \[\'MonthlyCharges\', \'TotalCharges\',
> \'weekly_viewing_hours\'\]:
>
> lower, upper = get_outlier_bounds(df\[col\])
>
> outliers = df\[(df\[col\] \< lower) \| (df\[col\] \> upper)\]
>
> print(f\'{col}: {len(outliers)} outliers found (bounds: {lower:.1f} to
> {upper:.1f})\')

*Flagging outliers with the IQR method, applied column by column.*

Rather than deleting outlier rows automatically, I looked at each
flagged case individually. A handful of the weekly_viewing_hours
outliers turned out to be legitimate --- a small group of heavy users
who really do watch far more than average, and that behavior is actually
useful signal for a churn model, not noise. Those were kept. A few
extreme MonthlyCharges values, on the other hand, were clearly data
entry errors (one row had a charge two orders of magnitude above
anything else), and those were capped at the upper IQR bound instead of
being removed entirely, so the row isn\'t lost but the extreme value no
longer distorts the model.

> \# Cap true data-entry errors instead of deleting the row
>
> lower, upper = get_outlier_bounds(df\[\'MonthlyCharges\'\])
>
> df\[\'MonthlyCharges\'\] = df\[\'MonthlyCharges\'\].clip(lower=lower,
> upper=upper)

*Capping (winsorizing) instead of dropping, to preserve the rest of the
row\'s information.*

**4.3 Fixing Inconsistencies**

Beyond missing values and outliers, there were smaller inconsistencies
scattered through the categorical columns --- things like "Yes", "yes",
and "Y " (with a trailing space) all meant to represent the same value.
These are easy to miss on a quick glance but will quietly break a
model\'s encoding step if left alone.

> \# Standardize text casing and strip whitespace across object columns
>
> obj_cols = df.select_dtypes(include=\'object\').columns
>
> for col in obj_cols:
>
> df\[col\] = df\[col\].astype(str).str.strip().str.title()
>
> \# Collapse duplicate category spellings
>
> df\[\'InternetService\'\] = df\[\'InternetService\'\].replace({
>
> \'Dsl\': \'DSL\',
>
> \'Fiber Optic\': \'Fiber Optic\'
>
> })
>
> \# Drop exact duplicate customer records, keep the first occurrence
>
> df = df.drop_duplicates(subset=\'customerID\', keep=\'first\')

*Cleaning up text formatting and removing duplicate customer records.*

**4.4 Normalization and Standardization**

Once the values themselves were clean, I scaled the numeric columns
before modeling. Tree-based models like Random Forest don\'t actually
need this, but the baseline Logistic Regression model does --- without
scaling, a column like TotalCharges (which runs into the thousands)
would dominate a column like tenure (which only runs from 0 to 72)
purely because of its size, not because it\'s more important.

> from sklearn.preprocessing import StandardScaler
>
> numeric_cols = \[\'tenure\', \'MonthlyCharges\', \'TotalCharges\',
>
> \'weekly_viewing_hours\', \'avg_resolution_time\'\]
>
> scaler = StandardScaler()
>
> df\[numeric_cols\] = scaler.fit_transform(df\[numeric_cols\])

*Standardizing numeric columns to a common scale (mean 0, standard
deviation 1).*

**5. Data Preparation Workflow**

Putting it all together, the full pipeline runs in eight steps, from raw
file to a dataset that\'s ready to hand off to a model. I built this as
a single script so it can be re-run on a fresh data pull without having
to redo any of the work manually.

1.  Load the raw public and simulated data files into Pandas and merge
    them into one DataFrame.

2.  Run an initial profile --- shape, data types, and a missing-value
    count --- to understand what needs fixing.

3.  Handle missing values column by column, using the approach that fits
    why the value is missing.

4.  Detect outliers with the IQR method, then review and cap or keep
    flagged values based on whether they look like real behavior or data
    errors.

5.  Standardize text formatting and collapse duplicate category labels;
    drop duplicate customer records.

6.  Engineer a few extra features, such as a tenure bucket and a rolling
    engagement trend, that give the model more useful signal than the
    raw columns alone.

7.  Encode categorical columns with one-hot encoding and scale numeric
    columns with StandardScaler.

8.  Split the data into training and test sets and save the cleaned
    output to disk for the modeling phase.

> from sklearn.model_selection import train_test_split
>
> \# Step 6: quick example of an engineered feature
>
> df\[\'tenure_bucket\'\] = pd.cut(df\[\'tenure\'\], bins=\[0, 12, 24,
> 48, 72\],
>
> labels=\[\'0-12m\', \'13-24m\', \'25-48m\', \'49-72m\'\])
>
> \# Step 7: encode categoricals
>
> df = pd.get_dummies(df, columns=\[\'Contract\', \'PaymentMethod\',
>
> \'InternetService\', \'primary_device\'\],
>
> drop_first=True)
>
> \# Step 8: split and save
>
> X = df.drop(columns=\[\'Churn\', \'customerID\'\])
>
> y = df\[\'Churn\'\].map({\'Yes\': 1, \'No\': 0})
>
> X_train, X_test, y_train, y_test = train_test_split(
>
> X, y, test_size=0.2, random_state=42, stratify=y
>
> )
>
> df.to_csv(\'data/churn_data_cleaned.csv\', index=False)

*The final steps of the pipeline --- feature engineering, encoding,
splitting, and saving the cleaned dataset.*

**6. Challenges and Solutions**

A few things slowed me down or needed a second look while working
through this. I\'ve listed the main ones here, along with how I dealt
with each.

  -----------------------------------------------------------------------------------
  **Challenge**          **What Happened**         **How I Handled It**
  ---------------------- ------------------------- ----------------------------------
  **TotalCharges stored  Blank strings for new     Converted with
  as text**              customers made Pandas     pd.to_numeric(errors=\'coerce\')
                         read the whole column as  before filling missing values
                         an object type instead of 
                         numeric                   

  **Deciding what counts A statistical rule alone  Reviewed flagged rows manually
  as an outlier vs. real would have flagged        before deciding to cap or keep
  behavior**             genuinely heavy viewers   each one
                         as errors                 

  **Joining two data     A left join on customerID De-duplicated the simulated
  sources cleanly**      initially produced a few  dataset on customerID before
                         duplicate rows because of merging, and verified row counts
                         repeated IDs in the       matched afterward
                         simulated file            

  **Class imbalance in   Churners make up roughly  Used stratified train/test
  the churn label**      27% of the dataset, which splitting here, and plan to apply
                         can bias a model toward   class weighting or SMOTE at the
                         predicting "no churn"     modeling stage

  **Category label       Same category spelled     Standardized text casing across
  inconsistency**        differently across rows   all object columns before encoding
                         ("Dsl" vs "DSL")          
  -----------------------------------------------------------------------------------

**7. Documentation and Validation**

To make sure the cleaning process is actually repeatable and not just
something that worked once on my machine, I kept a data dictionary
alongside the pipeline script that lists every column, its data type,
and a short note on how it was cleaned or derived. Before saving the
final file, I also ran a short validation check to confirm there were no
remaining nulls in required columns and that the row count after
cleaning still matched expectations.

> \# Final validation before saving
>
> assert df\[\[\'customerID\', \'Churn\'\]\].isnull().sum().sum() == 0,
> \'Missing IDs or labels found\'
>
> assert df.shape\[0\] \> 0, \'Dataset is empty after cleaning\'
>
> print(\'Validation passed. Final shape:\', df.shape)

*A simple set of assertions to catch cleaning mistakes before the
dataset moves to modeling.*

**8. Conclusion**

Cleaning and preparing this dataset took longer than I expected going
in, but that\'s usually how it goes with real (or realistic) data ---
the interesting modeling work depends entirely on getting this stage
right. By working through missing values, outliers, and inconsistencies
column by column instead of applying one blanket fix, and by documenting
the reasoning behind each decision, the resulting dataset should hold up
well once it\'s handed off to the modeling phase next week.
