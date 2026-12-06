# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository contains an end-to-end synthetic subscriber churn, segmentation,
spend-risk, support-ticket, retrieval, and retention-briefing project. Parts A-C
produce and score subscriber data; Part D adds the offline language-model
copilot.

## Reproduce

Run in this order from the repository root with Python 3.11 or 3.12:

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
$env:LLM_MODE="mock"
python generate_data.py
python audit_raw.py
python clean_all.py
python store_and_query.py
python build_model.py
python preprocess.py
python hyperparameter_tuning.py
python threshold_evaluation.py
python explain_persist_score.py
python Kmeans_clustering.py
python spend_model.py
python build_segments.py
python ticket_classifier.py
python ticket_extraction.py
python rag.py
python copilot.py
```


## Part A

## Raw Data Cleaning Documentation

### Subscribers cleaning rules

1. Removed 15 exact duplicate subscriber rows.
2. Standardised city names by trimming spaces, ignoring case
   and mapping alternative spellings to seven standard cities.
3. Standardised auto_renew values to Yes and No.
4. Replaced 6 invalid ages outside 10-100 with missing values.
5. Preserved existing missing values in age and payment_mode.
6. Saved 2400 subscriber records.

### Recharges cleaning rules

1. Removed 60 exact duplicate recharge rows.
2. Removed 10 rows belonging to unknown subscribers.
3. Converted recharge status values to lowercase.
4. Converted amount_inr values to numeric.
5. Rebuilt 364 invalid or missing recharge amounts
   using the subscriber's monthly_recharge_inr.
6. Parsed recharge_date into dates.
7. Invalid dates after parsing: 0.
8. Saved 12985 recharge records.

### Plans

1. Copied plans.csv unchanged from data/raw to data/clean.

### Final reference checks

- Successful recharges: 11442
- Failed recharges: 1422
- Pending recharges: 121
- Total successful recharge amount: INR 6,457,573

### Output files

- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv
## Part B

Problem Framing – Subscriber Churn Prediction
Five Framing Questions
Question	Answer
What decision does the prediction drive?	Whether a subscriber should receive a retention intervention to reduce the likelihood of churn.
Who acts and what do they do differently?	The retention team reviews subscribers identified as high risk and takes appropriate action, such as contacting them and offering eligible retention benefits.
What is the exact target column?	churned
Is the target a number, category or absent?	It is a binary categorical target represented numerically: 1 = churned, 0 = not churned.
What does a wrong prediction cost?	Missing a subscriber who leaves (false negative) costs INR 1,200 in lost revenue. Offering a retention deal to a subscriber who would have stayed (false positive) costs INR 300.
Class Balance

The cleaned subscriber dataset contains 2,400 distinct subscribers.

Churn class	Count	Percentage
Churned (1)	514	21.42%
Not churned (0)	1,886	78.58%
Total	2,400	100%
Business Objective

The objective is to identify subscribers who are likely to leave so that the retention team can intervene before they churn.

Since missing a subscriber who leaves costs INR 1,200, compared with INR 300 for an unnecessary retention offer, the project should pay particular attention to identifying actual churners while controlling unnecessary retention spending.
Preprocessing Without Data Leakage

A ColumnTransformer was created with two preprocessing pipelines.

Numeric features:

SimpleImputer(strategy="median")
StandardScaler()

Categorical features:

SimpleImputer(strategy="most_frequent")
OneHotEncoder(handle_unknown="ignore")

The preprocessing transformer was fitted only on the training dataset. Validation data was transformed using the already-fitted transformer.

Preprocessing Results
Measurement	Result
Output columns	31
Learned median age	38.0
Scaler mean of tenure_months	22.65
Full-data mean of tenure_months	22.46
Missing values after training transformation	0
Missing values after validation transformation	0

The scaler's training mean differs from the full-data mean because the scaler learns its statistics from the training subset only, while the full-data mean includes training, validation and test observations.

All subsequent machine learning models use a Pipeline containing the same preprocessing transformer to ensure consistent processing and prevent data leakage.
Hyperparameter Tuning Using Cross-Validation
Method

StratifiedKFold was used with:

n_splits = 5
shuffle = True
random_state = 42

GridSearchCV was used with scoring="f1". Both searches used training data only, with the preprocessing steps included inside each model Pipeline.

Logistic Regression Results

The Logistic Regression pipeline was tuned over C = [0.01, 0.1, 1, 10, 100].

Measurement	Result
Parameter combinations	5
Cross-validation fits	25
Best C	100
Best mean CV F1	0.507
Standard deviation	0.035

Every C value greater than or equal to 0.1 achieved an F1 score within 0.01 of the best result.

Random Forest Results

The Random Forest pipeline was tuned over:

n_estimators = [50, 100, 150]
max_depth = [3, 4, 5, 6, 8]
max_features = [3, 4, 5]
Measurement	Result
Parameter combinations	45
Cross-validation folds	5
Total CV fits	225
Best n_estimators	100
Best max_depth	8
Best max_features	5
Best mean CV F1	0.434
Standard deviation	0.060
Model Consistency

Logistic Regression is more consistent across folds because its F1 standard deviation (0.035) is lower than Random Forest's (0.060). Lower variation indicates more stable performance across different data splits, which is important when estimating how reliably a model will generalise to unseen subscribers.

Conclusion

Both models were tuned using five-fold stratified cross-validation on the training set only. Logistic Regression achieved the higher mean cross-validated F1 and showed more consistent performance across folds than Random Forest.
Cost-Based Alert Threshold Selection and Final Test Evaluation
A. Business Cost Function

The cost of missing a subscriber who churns is INR 1,200, while the cost of making an unnecessary retention offer is INR 300.

Total cost = (1,200 × False Negatives) + (300 × False Positives).

B. Validation Threshold Selection

Thresholds from 0.10 to 0.90 in increments of 0.05 were evaluated using validation probabilities.

Model	Selected Threshold	Validation Cost
Random Forest	0.30	INR 51,900
Logistic Regression	0.20	INR 56,400

The cheapest threshold was selected separately for each model using validation cost only.

C. Final Test Evaluation

Each model was evaluated on the test set using its selected validation threshold.

Metric	Random Forest	Logistic Regression
Threshold	0.30	0.20
True negatives	311	275
False positives	66	102
False negatives	29	17
True positives	74	86
Precision	0.529	0.457
Recall	0.718	0.835
F1	0.609	0.591
Total cost	INR 54,600	INR 51,000
D. Reference Policy Comparison
Policy	Cost
No action	INR 123,600
Offer everybody	INR 113,100
E. Final Model Selection

Random Forest was selected based on its lower validation cost of INR 51,900 compared with INR 56,400 for Logistic Regression.

Although Logistic Regression is easier to interpret and achieves higher test recall, Random Forest provides a better balance of precision and recall and achieves a higher test F1 score. Feature importance and individual prediction explanations can help the retention desk understand the Random Forest recommendations.

The selected Random Forest model achieved a test cost of INR 54,600, recall of 0.718 and F1 score of 0.609. Its cost is approximately 44% of the no-action policy cost, satisfying all three final acceptance requirements.

The test set was reserved for final evaluation and was not used to select the alert threshold or choose the model.
Explainability, Model Persistence and Test Scoring
A. Random Forest Feature Importance

Feature importance was extracted using feature_importances_ from the tuned Random Forest model. Feature names were obtained using the preprocessing pipeline's get_feature_names_out().

The most important features were:

support_calls_90d – Frequent support calls indicate customer dissatisfaction and increased churn risk.
recency_days – A longer period since the last successful recharge indicates possible disengagement.
tenure_months – Customer tenure helps identify differences in retention risk between new and established subscribers.
[Insert actual fourth feature and importance]
[Insert actual fifth feature and importance]
B. Logistic Regression Coefficients

The Logistic Regression coefficients were examined to understand the direction of each feature's relationship with churn.

Feature	Expected sign	Business interpretation
support_calls_90d	Positive	More support calls increase churn risk.
tenure_months	Negative	Longer customer tenure reduces churn risk.
n_failed_6m	Positive	More failed recharges increase churn risk.

Positive coefficients increase predicted churn log-odds, while negative coefficients decrease predicted churn log-odds.

C. Model Persistence

The selected model pipeline was saved using joblib.dump() to:

outputs/churn_model.joblib

It was subsequently reloaded using joblib.load().

Prediction reproducibility was checked by comparing the original and reloaded model predictions on the test set.

Results:

Probabilities exactly match: True
Predictions exactly match: True

The selected model and its chosen alert threshold were saved separately.

D. Test Subscriber Scores

The final test predictions were saved to:

outputs/test_scores.csv

The file contains 480 subscriber records with these columns:

subscriber_id
churn_probability
churned

The churned column represents the predicted churn class using the selected validation-based alert threshold.

E. Data Leakage Prevention

No imputer, scaler, encoder or threshold search saw test rows during model training, preprocessing or threshold selection.

The datasets were used in the following order:

Training set (1,440 rows): Used to fit preprocessing, train models and perform five-fold cross-validation hyperparameter tuning.
Validation set (480 rows): Used to select the cheapest alert threshold for each model and choose the final model using validation cost.
Test set (480 rows): Used only once for final model evaluation and generation of subscriber churn scores.

The final selected pipeline was saved and reloaded, and its predictions were verified to match the original predictions exactly.

## Part C

Part C builds four K-means segments, fits the spend model on active subscribers,
and combines churn probability with the predicted next-cycle recharge to rank
revenue at risk. The priority list contains 15 subscribers and is stored in
`outputs/retention_priority.csv`. The segment mapping is stored in
`outputs/segments.csv`.

## Part D

### D1. LLM client

`llm_client.py` sends `openai/gpt-4o-mini`, builds Authorization and
Content-Type headers, retries HTTP 429 with a 0.05-second base delay and
exponents 0, 1 and 2, and raises immediately for 400, 401 and 404. The 30-call
demonstration performs 33 mock `post` calls and recovers exactly 3 rate-limited
responses. Missing Authorization produced the 401 reference and an incorrect
URL produced 404. `max_tokens=3` produces `finish_reason="length"`. The mock
without prior turns replied `I do not know your name.`; with `My name is Asha.`
and an assistant turn in the message history it replied `Your name is Asha.`.

Set `LLM_MODE=live` only for a real endpoint; set `LLM_URL` and `LLM_API_KEY`.
No key is stored in source. Mock mode is the reproducible default.

### D2. Ticket classifier

| Prompt | Valid labels | Correct | Accuracy | Recovered 429s |
|---|---:|---:|---:|---:|
| Weak | 0/146 | 0 | 0.00% | 18 |
| Strong zero-shot | 146/146 | 123 | 84.25% | 18 |
| Few-shot | 146/146 | 142 | 97.26% | 18 |

`outputs/ticket_classification.csv` contains `ticket_id`, `true_category`,
`zero_shot`, and `few_shot`.

The four few-shot errors are T0041, T0094, T0110, and T0136. All four mention
two intents: a primary ticket intent and a second, passing intent. One practical
fix is to add mixed-intent examples and a rule that chooses the customer's
primary requested action. An alternative is to reject ambiguous mixed intents
for a support review instead of guessing a single label.

Chain-of-thought prompting is worth its extra token cost for genuinely difficult
cases that need intermediate reasoning, especially when policy steps or audit
trails matter. It is not needed here because the mock is classified reliably by
few-shot keyword and label evidence, and the task requires only a label.

### D3. Structured extraction

Pydantic converted `urgency="3"` to integer 3. `urgency=9` reported field
`urgency` and error type `less_than_equal`. `category="refund"` reported field
`category` and error type `literal_error`.

The extraction run processed 150 tickets in file order. Results are in
`outputs/ticket_extractions.jsonl`. It produced 118 first-attempt valid records,
28 valid records after one retry, and 4 `manual_review` records. There were 32
first-attempt failures: 16 invalid JSON replies (12 chatty/prose-wrapped and 4
unreadable `...` tickets) and 16 valid JSON replies with schema violations
(6 urgency 7 values and 10 category values outside the list). The client
recovered 23 rate-limited responses. Among the 146 valid records, 31 have
`wants_refund=true` and 75 have a null `subscriber_id`.

In production, `manual_review` tickets should enter a human queue with the
original text, bad model reply, parser errors and retry count. Valid records
can be stored automatically, and low-confidence or unresolved cases should never
be silently dropped.

### D4. Policy retrieval

The 400/60 chunking run produced 13 chunks: cancellation 2, plan change 3,
recharge and refund 3, retention offers 3, and technical support 2. Chroma uses
cosine distance with the built-in ONNX MiniLM-L6-v2 embedding function. It was
chosen because this environment uses Python 3.14, which is outside the reference
3.11/3.12 setup. Similarity is reported as `1 - distance`.

Retrieval evaluation:

- Top-3 file hit: 12/12 answerable questions.
- Top-1 file hit: 12/12 answerable questions.
- Answerable top-1 similarity range: 0.334 to 0.637; mean 0.5135.
- Unanswerable top-1 similarities: 0.069392, -0.046615, 0.295445, 0.303702.
- Keyword baseline top-1: 9/12.
- 400/60 grounded facts: 12/12; 4/4 unanswerable questions returned the exact
  fallback; all ungrounded answers received the same confident invented answer.

A rejection threshold of approximately 0.32 was chosen near the boundary. The
lowest answerable similarity is 0.334 and the highest unanswerable similarity is
0.304, leaving only about 0.030 margin. This threshold is therefore sensitive to
an embedding-build or model-library change.

Meaning-based search beats keyword matching because paraphrased questions such as
`top-up`, `money deducted`, `cheaper pack`, and `long-term subscriber` use
different words while referring to the same policy facts. The closest
unanswerable question to the answerable range is `Is international roaming
available on the mobile app?`, at 0.303702; it partly overlaps plan/mobile policy
vocabulary but contains no supported policy fact.

The 200/30 rebuild produced 25 chunks. The expected fact appeared in the top-3
chunks for 11/12 answerable questions, and 8/12 grounded answers contained the
expected fact. Smaller chunks split policy sentences and lose nearby context,
which can separate a fact from the words needed to retrieve it; the larger
400/60 chunks preserve more complete policy statements.

### D5. Retention copilot

All 15 subscribers were rescored with `outputs/churn_model.joblib`, and each
saved priority probability agreed with the rescore to four decimal places. The
script validated every reply with Pydantic, checked subscriber ID and risk band,
and required `retention_offers_policy.txt` as the source.

The actual run produced 15 valid briefs: 10 High, 3 Medium, and 2 Low. The
distinct recommended-action counts are:

| Rule-derived action | Count |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 2 |
| Loyalty discount of 15 percent | 2 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies | 5 |

Subscriber TP01015 has a rescored probability of 0.4021, so it is High in this
library/build and receives the 15-percent loyalty rule because it has tenure
16 months and only 2 failed recharges.

The rule table is:

| Risk band and facts | Recommended action |
|---|---|
| High and failed recharges >= 3 | Auto-renew setup call and 7-day grace extension |
| Otherwise High and tenure >= 12 months | Loyalty discount of 15 percent |
| Otherwise High | Free add-on pack for 2 months |
| Medium or Low | No retention offer applies |

Every JSONL brief is in `outputs/retention_briefs.jsonl` and carries
`retention_offers_policy.txt` as `policy_source`.

## Limitations and Next Steps

- The subscribers, recharges, tickets and policy documents are synthetic, so
  real-world language and operational distributions may differ.
- The churn observation and recharge window cover only one snapshot ending
  2026-03-31.
- The mock is deterministic and not a real hosted language model.
- The priority list is built from test-set-style subscriber scores and may rank
  differently as a model library or threshold changes.
- The retrieval threshold is based on a thin 0.030 similarity margin and should
  be calibrated on a real held-out policy set before production.
- Mixed-intent tickets can require routing to human review rather than a single
  classification label.
- The next step would be to use real policy data, human-reviewed labels,
  prompt/evaluator monitoring and a hosted model with security and privacy controls.