# Tata Play Subscriber Retention & Support Copilot

## Overview
Offline capstone implementation using the supplied deterministic synthetic dataset and mock chat-completion service. This is a fictional demonstration, not an official Tata Play service. No live customer data, external API or API key is needed.

## Reproduce
From the repository root with Python 3.10+ in a virtual environment:

```bash
python -m pip install -r requirements.txt
python generate_data.py
python part_a.py
python run_sql.py
python part_b.py
python part_c.py
python copilot.py
```

Or execute `run_all.py` to capture logs and generate compatibility output files. `generate_data.py` and `mock_llm.py` are unmodified supplied files. The model should be regenerated locally rather than loading an incompatible or untrusted joblib file. Original environment freeze retained separately for reference; minimum direct dependencies are in requirements.txt.

## Part A — Data audit and SQL
The scripts inspect schema, nulls, duplicates, normalize city and payment statuses, remove orphan recharge rows, repair INR amounts using known monthly recharge amount, mark impossible ages missing, and create clean CSVs and SQLite tables. Raw subscribers: 2,415; clean: 2,400. Raw recharges: 13,055; clean: 12,985 after removing 60 duplicates and 10 orphans. Missing age and payment mode are handled by the fitted model's preprocessing. SQL reports plan/city churn, monthly recharge performance, payment mode and auto-renew, failed recharges and priority support cases. See outputs/data_audit.txt and outputs/sql_results.txt.

## Part B — Predictive analytics and segmentation
Observation cutoff: 31 March 2026. Target: April churn. Exclude closure_request_logged and next_cycle_recharge_inr as leakage. Use successful/failed recharge counts and recency, subscriber characteristics and usage. Stratified 60/20/20 split: 1,440 training, 480 validation, 480 test; random seed 42. Training-only median/mode imputation, standardization and one-hot encoding. Three-fold stratified CV selects hyperparameters by ROC-AUC. Compare Logistic Regression and Random Forest; choose threshold using validation cost subject to recall >=0.55 and F1 >=0.50. Cost = 1200*FN + 300*FP. Test set used after selection.

Selected random forest: threshold 0.30; test accuracy 0.8167, recall 0.7184, precision 0.5564, F1 0.6271, ROC-AUC 0.8694; TN=318, FP=59, FN=29, TP=74. Cost INR 52,500, below the INR 74,160 ceiling. All three recovered test gates pass. Full results in model_metrics.json and threshold_sweep.csv. Test scores contain 480 rows. High risk is at or above threshold, Medium at or above half the threshold, Low otherwise (demonstration risk bands).

Exploratory KMeans uses standardized usage, spend, tenure, and add-ons; compare k=2–6 by silhouette. Selected k=2: higher-use/higher-value (951, churn 12.30%) and lower-use/lower-value (1,449, churn 27.40%). Clusters do not use churn labels; churn rates are descriptive after clustering. Priority ranking uses predicted probability times monthly recharge as a revenue-at-risk proxy, not a causal estimate. Scores for training accounts are in-sample and not an unbiased evaluation.

## Part C — Ticket intelligence
All 150 tickets evaluated with zero-shot and few-shot prompts using only provided separate examples. Accuracy 84.00% vs 96.67%; macro F1 83.75% vs 96.25%. Structured extraction validates exact keys, subscriber ID, enum, urgency 1–5 and a strict boolean. Invalid JSON/schema receives one repair prompt; four unreadable tickets go to human review. 146/150 valid (97.33%). Client retries simulated 429 errors with a bounded retry count, tracks tokens, checks response status and truncation. Usage is estimated by the supplied mock; no actual charges. See ticket_metrics.json, ticket_classification.csv, ticket_extractions.jsonl and ticket_dead_letters.csv.

## Part D — Policy QA and retention copilot
Sentence chunks retain file source and index. TF-IDF unigrams/bigrams with basic synonym normalization retrieves top three candidates. A similarity gate abstains if evidence is weak; the mock receives only retrieved context, and answers must be supported by a retrieved chunk. Evaluation: 15/16 correct, all 4 unsupported questions abstained, 11/12 answerable questions correct, top-3 source recall 12/12. One supported question about consecutive offers is incorrectly abstained. No answer labels are used by the retrieval implementation. `python copilot.py --question "Can I switch to a cheaper pack right away?"` runs a query; `python copilot.py --subscriber TP00001` generates a draft brief. Default mode ranks all subscribers and generates ten high-risk briefs. Human approval and offer-history checks are mandatory, and no offer is applied automatically.

## Limitations
Synthetic data and offline mock do not establish real-world performance. The full original assessment rubric and original SQL file were not available in the review upload; SQL business questions, risk bands, retrieval implementation and output format are reasonable defaults rather than confirmed rubric specifications. TF-IDF is lexical retrieval rather than neural embeddings or an external vector database. Model metrics may vary with dependency versions. The cost model assumes fixed costs, not realized revenue. Recent offer history is absent; eligibility is provisional. This is not a published GitHub repository yet.

## Next steps
Compare against the original assessment rubric; check any mandated SQL questions, embedding/vector-store requirements, regression deliverables and output formats. Improve retrieval on paraphrased questions using separate validation data; evaluate model on independent real data before deployment. Add offer-history verification and audit controls. Review all source and outputs before publishing a public repository.
