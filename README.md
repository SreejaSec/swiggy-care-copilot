# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an AI/ML-based customer support project designed to predict refund risk, classify customer support tickets, and answer questions using company policy documents.

The project uses synthetic order and support ticket data for development and evaluation.

## Setup

1. Clone or download this repository.
2. Open the project folder in a terminal.
3. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to reproduce

Run the following commands from the project root:

```bash
python src/generate_data.py
python src/data.py
python src/eda.py
python src/features.py
```

These commands generate synthetic data, audit and clean the orders, perform exploratory data analysis, and create engineered features.

Additional model training, ticket classification, policy retrieval, and API execution steps are documented in the corresponding source files and reports.

## Run the API

Start the application:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000


## Repository layout

```text
swiggy-care-copilot/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── src/
├── tests/
├── models/
├── prompts/
├── reports/
├── app.py
├── requirements.txt
└── README.md
```

## Versions used

- Python: 3.13.1
- NumPy: 2.5.5
- Pandas: 3.1.2
- Scikit-learn: 1.10.0
- XGBoost: 3.4.1

---

# Results summary

The project combines refund-risk prediction, customer support ticket classification, and policy-based retrieval.

| Component | Selected model / approach | Evaluation result |
|---|---|---|
| Part B: Refund-risk prediction | XGBoost | 5-fold CV Average Precision: 0.3908 |
| Part C: Ticket classification | Sentence-embedding MLP | Macro-F1: 0.9722 |
| Part D: Policy retrieval | Section-based semantic retrieval | Hit@1: 83.33%; Hit@3: 91.67% |

Additional evaluation details:

- The ticket MLP correctly classified 175 of 180 test tickets.
- The TF-IDF Logistic Regression baseline achieved macro-F1 of 0.9554.
- The policy retrieval system correctly retrieved the expected policy at rank 1 for 10 of 12 evaluation questions and within the top 3 for 11 of 12 questions.
- The refund-risk model uses a classification threshold of 0.20.

See `docs/modelling_report.md`, `docs/text_report.md`, and `docs/rag_report.md` for detailed evaluation results.

# Model card

## Model overview

Swiggy Care Copilot contains three main ML/NLP components:

1. Refund-risk prediction using an XGBoost classifier.
2. Customer ticket classification using a sentence-embedding MLP.
3. Policy retrieval using semantic similarity over policy sections.

The components are integrated into a customer-care agent with tools and conversation memory.

## Intended use

The system is intended as an educational prototype for:

- Prioritising potentially high-risk refund cases.
- Classifying incoming customer support tickets.
- Retrieving relevant customer-care policies.
- Supporting customer-care agents with contextual responses.

It is not intended to make autonomous refund approvals, denials, or other consequential customer decisions.

## Training data

The project uses synthetic order and customer-support ticket data.

The data is suitable for demonstrating the ML pipeline, but it does not establish that the models will perform similarly on real customer data.

## Performance metrics

- Refund-risk XGBoost: CV Average Precision 0.3908.
- Ticket classification MLP: test macro-F1 0.9722.
- Policy retrieval: Hit@1 83.33%, Hit@3 91.67%.

The refund-risk model's training ROC AUC is 0.9910, compared with a cross-validation ROC AUC mean of 0.7349. The resulting training-CV gap of 0.2561 indicates substantial overfitting.

Therefore, its evaluation results should not be interpreted as evidence of production readiness.

## Fairness findings

Fairness was evaluated across the two available city-tier groups on the refund-risk test set.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Sample size | 634 | 166 |
| Positive cases | 67 | 18 |
| Risky share | 0.1215 | 0.2048 |
| Recall | 0.4328 | 0.5000 |
| Precision | 0.3766 | 0.2647 |

Absolute gaps:

- Risky share: 0.0834
- Recall: 0.0672
- Precision: 0.1119

The Tier-2 group has fewer positive cases, so its metrics should be interpreted cautiously. This analysis covers city tier only and does not establish fairness across all potentially relevant customer groups.

Potential mitigation includes improving subgroup representation, investigating error-rate differences, and monitoring subgroup performance.

## Known limitations

- Training and evaluation use synthetic data rather than real production data.
- The refund-risk model exhibits substantial overfitting.
- The refund-risk threshold of 0.20 was selected using test-set cost evaluation, which may produce optimistic estimates.
- Fairness evaluation is limited to city tier.
- Ticket classification and retrieval results are based on limited held-out evaluation samples.
- Semantic retrieval has two incorrect top-1 policy results in its 12-question evaluation.
- API session memory is maintained in application memory and is not persistent across application restarts.
- Production-scale latency, security, reliability, and model drift have not been established.

## Human oversight rule

A high-risk prediction is a prioritisation signal, not a final decision.

A human customer-care agent must review relevant order details and applicable policies before making a refund or compensation decision. The system must not automatically deny a refund based only on the predicted risk score.

# Monitoring and retraining

The following are proposed monitoring signals and operational triggers. They are recommendations for a future deployment, not results from a live production system.

| Monitoring signal | Proposed trigger | Recommended action |
|---|---|---|
| Refund rate | More than 20% relative increase from the preceding four-week baseline | Investigate changes in refund patterns and data quality. |
| Delivery delay distribution | Median or 90th-percentile delay changes by more than 20% from baseline | Check delivery operations and feature distribution drift. |
| Ticket category distribution | Any major category changes by more than 10 percentage points | Investigate new ticket patterns and consider classifier retraining. |
| Model performance | Average Precision or ticket macro-F1 falls by more than 0.05 from its evaluation baseline | Review labelled examples and retrain if justified. |
| Subgroup performance | A material increase in city-tier recall or precision gaps | Investigate subgroup errors and assess mitigation. |

Retraining should be performed only after reviewing data quality, distribution changes, model performance, and subgroup outcomes. A new model version should be evaluated before replacing the existing version.

# Versioning

## Current approach

The project currently uses Git for source-code and project version control.

Git-tracked artifacts include:

- Python source files and project configuration.
- Raw and processed datasets that are currently tracked.
- Existing model artifacts such as `models/model_v2.pkl`.
- Documentation and project files once committed.

Generated outputs and newly created files must be reviewed and intentionally added to Git when appropriate.

## DVC status and recommended approach

DVC is not currently configured in this repository.

For a larger or production-oriented project, DVC is recommended for versioning:

- Raw and processed datasets.
- Large trained model files.
- Model training outputs and experiment artifacts.

Git should continue to track source code, documentation, configuration, and DVC metadata files.

## Why code alone is insufficient

Reproducing a trained model requires more than the source code. The exact training data version, preprocessing steps, feature definitions, random seeds, dependency versions, and model configuration can all affect the result.

If the training dataset changes, running the same code may produce a different model. Data and model versioning help maintain reproducibility and traceability.

# Responsible AI checklist

| Responsible AI consideration | Status | Evidence or explanation |
|---|---|---|
| Representativeness of data | Not met | Synthetic data is used; real-world representativeness has not been established. |
| Missing values and outliers | Met | Data audit and preprocessing are documented in `docs/data_audit.md`. |
| Bias evaluation across groups | Not met | Fairness analysis covers city tier only; other relevant groups have not been evaluated. |
| Cross-validation stability | Not met | Five-fold CV was performed, but the XGBoost training-CV gap of 0.2561 indicates substantial overfitting. |
| Model explainability | Met | Model evaluation and feature analysis are documented in `docs/modelling_report.md`; feature importance is not causal evidence. |
| Privacy protection | Not met | Synthetic data is used, but a full production privacy and security assessment has not been performed. |
| Human oversight for high-risk cases | Met | High-risk predictions are intended for human review, not automatic refund denial. |
| Monitoring and retraining plan | Met | Proposed monitoring signals and retraining triggers are documented in this README; live monitoring is not implemented. |

These checklist statuses describe the current educational prototype and should be reassessed before any real-world deployment.