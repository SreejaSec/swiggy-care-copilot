# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an AI/ML-based customer support project designed to predict refund risk, classify customer support tickets, retrieve relevant company policies, and assist customer-care agents through an integrated agent with tools and conversation memory.

The project demonstrates an end-to-end machine learning and NLP workflow using synthetic order and support ticket data.

### Main capabilities

- **Refund-risk prediction:** Identifies orders that may require additional attention.
- **Customer segmentation:** Groups customers based on their ordering behaviour.
- **Ticket classification:** Classifies incoming support tickets into relevant categories.
- **Policy retrieval:** Retrieves relevant policy sections using semantic similarity.
- **Care agent:** Combines order lookup, refund-risk prediction, policy retrieval, and conversation memory.
- **REST API:** Exposes the project functionality through FastAPI endpoints.

**Data note:** This project uses synthetic data. It does not use actual Swiggy customer or operational data.

---

## Setup

### Prerequisites

- Python 3.13.1
- Git
- Internet connection for installing dependencies and downloading pretrained sentence-embedding model weights

### Installation

1. Clone the repository:

```powershell
git clone https://github.com/SreejaSec/swiggy-care-copilot.git
```

2. Navigate to the project directory:

```powershell
cd swiggy-care-copilot
```

3. Create a virtual environment:

```powershell
python -m venv venv
```

4. Activate the virtual environment:

```powershell
venv\Scripts\activate
```

5. Install the dependencies:

```powershell
pip install -r requirements.txt
```

---

## How to reproduce

Run the following commands from the project root in the listed order.

### Part A: Data audit, cleaning, EDA and feature engineering

Generate the synthetic datasets:

```powershell
python src/generate_data.py
```

Audit and clean the order data:

```powershell
python src/data.py
```

Perform exploratory data analysis:

```powershell
python src/eda.py
```

Generate engineered features:

```powershell
python src/features.py
```

### Part B: Customer segmentation and refund-risk modelling

Perform customer segmentation:

```powershell
python src/segments.py
```

Create the stratified train-test split:

```powershell
python src/split_data.py
```

Train the baseline models:

```powershell
python src/train_baselines.py
```

Train the advanced models and perform cross-validation:

```powershell
python src/train_advanced.py
```

Run the main model selection, tuning, threshold analysis, interpretation and fairness workflow:

```powershell
python src/train.py
```

### Part C: Support ticket classification

Train the TF-IDF Logistic Regression classifier:

```powershell
python src/train_ticket_classifier.py
```

Train the sentence-embedding MLP classifier:

```powershell
python src/train_ticket_mlp.py
```

### Part D: Policy retrieval and evaluation

Build and save the policy section embedding store:

```powershell
python -c "from src.rag import run_task3; run_task3()"
```

Evaluate policy retrieval:

```powershell
python src/rag.py
```

The sentence-embedding workflow downloads pretrained model weights and may take longer during its first execution.

### Part E: Care agent, tools and memory

The care agent integrates order lookup, compensation calculation, refund-risk prediction, policy search, and conversation memory.

The implementation is available in:

- `src/tools.py`
- `src/agent.py`
- `src/memory.py`
- `src/llm.py`

The agent scenarios and memory-session checks are standalone validation scripts (not pytest-collected tests). Run them separately:

```powershell
python -c "import runpy; runpy.run_path('tests/test_agent_scenarios.py')"

### Part F: API and testing

Start the FastAPI application:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation in a browser:

```text
http://127.0.0.1:8000/docs
```

Run the automated test suite from another terminal:

```powershell
python -m pytest -v
```

---

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API and model health. |
| POST | `/predict-risk` | Predicts refund risk for an order. |
| POST | `/triage` | Classifies a customer support ticket. |
| POST | `/ask` | Processes customer messages using the care agent and session memory. |

API request and response examples, validation tests, and response timings are documented in `docs/api_log.md`.

---

## Repository layout

```text
swiggy-care-copilot/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── data_audit.md
│   ├── eda_findings.md
│   ├── modelling_report.md
│   ├── text_report.md
│   ├── rag_report.md
│   ├── agent_report.md
│   └── api_log.md
│
├── models/
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── model_registry.md
│   └── other trained model artifacts
│
├── notebooks/
│
├── prompts/
│   └── system_prompt.md
│
├── reports/
│   └── batch_predictions.csv
│
├── src/
│   ├── data.py
│   ├── eda.py
│   ├── features.py
│   ├── generate_data.py
│   ├── segments.py
│   ├── split_data.py
│   ├── train_baselines.py
│   ├── train_advanced.py
│   ├── train.py
│   ├── predict.py
│   ├── train_ticket_classifier.py
│   ├── train_ticket_mlp.py
│   ├── text.py
│   ├── rag.py
│   ├── tools.py
│   ├── agent.py
│   ├── memory.py
│   └── llm.py
│
├── tests/
│   ├── test_api.py
│   ├── test_agent_memory_session.py
│   └── test_agent_scenarios.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Results summary

The project combines refund-risk prediction, customer support ticket classification, policy retrieval, and an integrated customer-care agent.

| Component | Selected model / approach | Evaluation result |
|---|---|---|
| Part B: Customer segmentation | K-Means | 3 segments; silhouette score 0.700049 |
| Part B: Refund-risk prediction | XGBoost | 5-fold CV Average Precision: 0.3908 |
| Part C: Ticket classification | Sentence-embedding MLP | Test macro-F1: 0.9722 |
| Part C: Baseline ticket classification | TF-IDF Logistic Regression | Test macro-F1: 0.9554 |
| Part D: Policy retrieval | Section-based semantic retrieval | Hit@1: 83.33%; Hit@3: 91.67% |

### Additional evaluation findings

- The ticket classification MLP correctly classified 175 of 180 test tickets.
- The TF-IDF Logistic Regression baseline correctly classified 172 of 180 test tickets.
- The policy retrieval system retrieved the expected policy at rank 1 for 10 of 12 evaluation questions and within the top 3 for 11 of 12 questions.
- The refund-risk model uses a classification threshold of 0.20.
- The policy retrieval system returned the configured refusal response for all 3 out-of-scope test questions.

Detailed results are available in:

- `docs/modelling_report.md`
- `docs/text_report.md`
- `docs/rag_report.md`
- `docs/agent_report.md`
- `docs/api_log.md`

---

# Model card

## Model overview

Swiggy Care Copilot contains three main ML/NLP components:

1. Refund-risk prediction using an XGBoost classifier.
2. Customer support ticket classification using a sentence-embedding MLP.
3. Policy retrieval using semantic similarity over policy sections.

These components are integrated into a customer-care agent with tools and conversation memory.

## Intended use

The system is intended as an educational prototype for:

- Prioritising potentially high-risk refund cases.
- Classifying incoming customer support tickets.
- Retrieving relevant customer-care policies.
- Supporting customer-care agents with contextual responses.

It is not intended to make autonomous refund approvals, denials, or other consequential customer decisions.

## Training data

The project uses synthetic order and customer-support ticket data.

The data is suitable for demonstrating the machine learning pipeline, but it does not establish that the models will perform similarly on real customer data.

## Performance metrics

- Refund-risk XGBoost: CV Average Precision 0.3908.
- Ticket classification MLP: test macro-F1 0.9722.
- Policy retrieval: Hit@1 83.33%, Hit@3 91.67%.

The refund-risk model's training ROC AUC is 0.9910, compared with a cross-validation ROC AUC mean of 0.7349.

The resulting training-CV gap of 0.2561 indicates substantial overfitting. Therefore, its evaluation results should not be interpreted as evidence of production readiness.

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

The Tier-2 group has fewer positive cases, so its metrics should be interpreted cautiously.

This analysis covers city tier only and does not establish fairness across all potentially relevant customer groups.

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

A human customer-care agent must review relevant order details and applicable policies before making a refund or compensation decision.

The system must not automatically deny a refund based only on the predicted risk score.

---

# Monitoring and retraining

The following are proposed monitoring signals and operational triggers. They are recommendations for a future deployment, not results from a live production system.

| Monitoring signal | Proposed trigger | Recommended action |
|---|---|---|
| Refund rate | More than 20% relative increase from the preceding four-week baseline | Investigate changes in refund patterns and data quality. |
| Delivery delay distribution | Median or 90th-percentile delay changes by more than 20% from baseline | Check delivery operations and feature distribution drift. |
| Ticket category distribution | Any major category changes by more than 10 percentage points | Investigate new ticket patterns and consider classifier retraining. |
| Model performance | Average Precision or ticket macro-F1 falls by more than 0.05 from its evaluation baseline | Review labelled examples and retrain if justified. |
| Subgroup performance | A material increase in city-tier recall or precision gaps | Investigate subgroup errors and assess mitigation. |

Retraining should be performed only after reviewing data quality, distribution changes, model performance, and subgroup outcomes.

A new model version should be evaluated before replacing the existing version.

---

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

Reproducing a trained model requires more than the source code.

The exact training data version, preprocessing steps, feature definitions, random seeds, dependency versions, and model configuration can all affect the result.

If the training dataset changes, running the same code may produce a different model. Data and model versioning help maintain reproducibility and traceability.

---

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

---

## Dependency versions

The project dependencies are pinned in `requirements.txt`.

Python version used: **3.13.1**

The dependency versions include:

- NumPy: 2.5.5
- Pandas: 3.1.2
- Tabulate: 0.10.0
- Scikit-learn: 1.10.0
- XGBoost: 3.4.1
- FastAPI: 0.168.4
- Uvicorn: 0.58.0
- Pydantic: 2.14.4
- Sentence Transformers: 6.3.0
- PyTorch: 2.16.0
- NLTK: 3.10.4
- Joblib: 1.6.0
- HTTPX: 0.29.0
- Pytest: 9.2.0

Refer to `requirements.txt` for the complete pinned dependency list.

---

## Project status

This repository represents an educational end-to-end AI/ML customer-care prototype covering data preparation, machine learning, NLP, semantic retrieval, agent workflows, conversation memory, and REST API integration.

All reported metrics are based on the project's synthetic datasets and documented evaluation procedures. They should not be interpreted as production performance guarantees.