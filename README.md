# Swiggy Care Copilot: Predict Refund Risk, Triage Tickets and Answer From Policy

An end-to-end machine learning and AI-powered customer care system that predicts refund risk, classifies customer support tickets, retrieves relevant policy information, and assists customers through a tool-using conversational agent.

## Project Overview

Food delivery platforms receive customer complaints about delayed orders, missing items, payment issues, cancellations, and application errors. Identifying high-risk orders and resolving customer queries efficiently can improve customer experience and reduce support workload.

**Swiggy Care Copilot** combines data analysis, machine learning, natural language processing, retrieval-augmented generation (RAG), conversational memory, and a REST API into one project.

**Data Disclaimer:** This project uses synthetic order and customer support ticket data for educational and demonstration purposes. It does not use actual Swiggy customer or operational data. Model performance on synthetic data should not be interpreted as real-world production performance.

### Key Capabilities

- Audit, clean, and explore order data.
- Engineer features and segment customers.
- Predict the probability of a refund.
- Classify customer support tickets.
- Retrieve relevant policy sections using semantic search.
- Answer customer questions using a tool-based AI agent.
- Maintain conversational memory across multiple turns.
- Expose core functionality through a FastAPI application.
- Validate API behavior using automated tests.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python 3.13 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| NLP | TF-IDF, sentence embeddings |
| Retrieval | Embeddings, cosine similarity |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest |
| Version control | Git, GitHub |

## Project Structure

```text
swiggy-care-copilot/
│
├── data/
│   ├── raw/
│   │   ├── orders.csv
│   │   ├── policies.md
│   │   └── tickets.csv
│   │
│   └── processed/
│       ├── customer_segments.csv
│       ├── orders_clean.csv
│       ├── orders_features.csv
│       ├── orders_model.csv
│       ├── policy_embedding_store.json
│       ├── predictions.csv
│       ├── split_indices.csv
│       ├── ticket_mlp_test_predictions.csv
│       ├── ticket_mlp_training_loss.csv
│       └── ticket_tfidf_test_predictions.csv
│
├── docs/
│   ├── agent_report.md
│   ├── api_log.md
│   ├── data_audit.md
│   ├── eda_findings.md
│   ├── modelling_report.md
│   ├── rag_report.md
│   └── text_report.md
│
├── models/
│   ├── logistic_regression_baseline.pkl
│   ├── model_registry.md
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── random_forest_baseline.pkl
│   ├── segmenter.pkl
│   ├── ticket_mlp_v1.pt
│   ├── ticket_tfidf_v1.pkl
│   └── xgboost_baseline.pkl
│
├── notebooks/
│   └── .gitkeep
│
├── prompts/
│   └── system_prompt.md
│
├── reports/
│   └── batch_predictions.csv
│
├── src/
│   ├── agent.py
│   ├── data.py
│   ├── eda.py
│   ├── features.py
│   ├── generate_data.py
│   ├── llm.py
│   ├── memory.py
│   ├── predict.py
│   ├── rag.py
│   ├── segments.py
│   ├── split_data.py
│   ├── text.py
│   ├── tools.py
│   ├── train.py
│   ├── train_advanced.py
│   ├── train_baselines.py
│   ├── train_ticket_classifier.py
│   ├── train_ticket_mlp.py
│   └── __init__.py
│
├── tests/
│   ├── test_agent_memory_session.py
│   ├── test_agent_scenarios.py
│   └── test_api.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Part A: Data Audit, Cleaning and Exploratory Data Analysis

The initial dataset contains 4,080 order records and 21 columns.

### Data Cleaning

- Identified and removed 80 duplicate records.
- Retained 4,000 unique orders.
- Handled missing values in restaurant ratings and customer age.
- Investigated injected outlier values.
- Validated the uniqueness of order identifiers.
- Prepared a cleaned dataset for subsequent analysis.

### Exploratory Data Analysis

The analysis covered:

- Descriptive statistics and five-number summaries.
- Mean, median, variance, standard deviation, and skewness.
- Interquartile range and outlier investigation.
- Correlation analysis.
- Refund rates across customer and order characteristics.
- City-tier, payment-method, and weather-based comparisons.

### Key Findings

| Metric | Result |
|---|---:|
| Initial records | 4,080 |
| Duplicate records removed | 80 |
| Clean records | 4,000 |
| Refund records | 427 |
| Overall refund rate | 10.675% |
| High-value orders identified | Approximately 410 |

**Output:** `data/processed/orders_clean.csv`

**Documentation:**
- `docs/data_audit.md`
- `docs/eda_findings.md`

### Reproduce Part A

Run these commands from the project root:

```powershell
python src/generate_data.py
python src/data.py
python src/eda.py
python src/features.py
```

## Part B: Customer Segmentation and Refund Risk Prediction

### Customer Segmentation

Customer segmentation was performed using clustering techniques to identify distinct customer behavior patterns.

The selected configuration used three clusters.

| Segment | Customers |
|---|---:|
| New / Occasional | 366 |
| Frequent Loyal | 412 |
| Premium High-Value | 270 |
| **Total** | **1,048** |

The selected clustering configuration achieved a silhouette score of approximately **0.7000**.

The fitted segmentation model is saved as:

`models/segmenter.pkl`

### Refund Risk Prediction

The project evaluates multiple machine learning approaches, including:

- Logistic Regression baseline.
- Random Forest baseline.
- XGBoost.
- Advanced model training and evaluation.

The selected XGBoost model achieved a five-fold cross-validation Average Precision score of approximately **0.3908**.

### Risk Threshold and Business Cost

A classification threshold of **0.20** was selected using the project’s cost evaluation.

| Parameter | Value |
|---|---:|
| Selected threshold | 0.20 |
| Evaluated cost | ₹6,735 |

The threshold was evaluated on the test set, so the reported cost may be optimistic. A separate validation set should be used for threshold selection in a production deployment.

### Model Evaluation and Limitations

The modelling analysis also examined the difference between training and cross-validation performance.

For the evaluated model:

- Training ROC-AUC: 0.9910
- Cross-validation ROC-AUC mean: 0.7349
- Train–CV gap: 0.2561

This difference indicates potential overfitting and should be considered when interpreting model performance.

### Fairness Analysis

Performance was compared across Metro and Tier-2 city groups.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Test samples | 634 | 166 |
| Positive cases | 67 | 18 |
| Risky share | 0.1215 | 0.2048 |
| Recall | 0.4328 | 0.5000 |
| Precision | 0.3766 | 0.2647 |

The analysis identifies differences in model behavior across the two groups. The smaller Tier-2 sample and positive-case count limit the strength of conclusions. This comparison is not a complete fairness assessment.

### Model Artifacts

- `models/logistic_regression_baseline.pkl`
- `models/random_forest_baseline.pkl`
- `models/xgboost_baseline.pkl`
- `models/model_v1.pkl`
- `models/model_v2.pkl`
- `models/model_registry.md`

### Reproduce Part B

```powershell
python src/segments.py
python src/split_data.py
python src/train_baselines.py
python src/train_advanced.py
python src/train.py
```

**Documentation:** `docs/modelling_report.md`

## Part C: NLP-Based Customer Ticket Classification

This component processes customer support messages and predicts their complaint category.

### Text Processing

The workflow includes:

- Text normalization and cleaning.
- Stopword removal.
- Stemming and lemmatization.
- Bag-of-Words representation.
- TF-IDF feature extraction.
- Class distribution analysis.
- Manual feature and text calculations.

### Classification Models

Two approaches were implemented:

1. TF-IDF-based classification.
2. A neural network classifier using 384-dimensional sentence embeddings.

### Evaluation Results

| Model | Macro F1-score | Correct predictions |
|---|---:|---:|
| TF-IDF Logistic Regression | 0.9554 | 172/180 |
| Sentence Embedding MLP | 0.9722 | 175/180 |

The sentence-embedding MLP achieved the stronger result on the evaluated test set.

### Model Artifacts

- `models/ticket_tfidf_v1.pkl`
- `models/ticket_mlp_v1.pt`

### Reproduce Part C

```powershell
python src/train_ticket_classifier.py
python src/train_ticket_mlp.py
```

**Documentation:** `docs/text_report.md`

## Part D: Retrieval-Augmented Generation (RAG)

The RAG component retrieves relevant policy information before generating an answer.

### Implementation

- Policy documents are divided into sections.
- Sections are further processed into fixed-size chunks.
- Sentence embeddings represent policy content.
- Cosine similarity is used to retrieve relevant information.
- Retrieved policy sections are passed to the answer-generation component.
- A minimum retrieval score is used to help handle out-of-scope queries.

The embedding representation uses 384-dimensional vectors.

### Retrieval Evaluation

| Metric | Semantic Retrieval | Keyword Retrieval |
|---|---:|---:|
| Hit@1 | 10/12 (83.33%) | 5/12 |
| Hit@3 | 11/12 (91.67%) | 8/12 |

### Out-of-Scope Evaluation

- Correctly refused 3 out of 3 evaluated out-of-scope queries.
- No incorrect refusals across the 12 evaluated in-scope queries.

### Additional Components

- Prompt template and example-based guidance.
- Retrieval evaluation.
- Deterministic mock LLM behavior for testing.
- RAG versus fine-tuning discussion.

**Output:** `data/processed/policy_embedding_store.json`

**Documentation:** `docs/rag_report.md`

### Reproduce Part D

Build and evaluate the policy retrieval workflow:

```powershell
python -c "from src.rag import run_task3; run_task3()"
```

Run the RAG module:

```powershell
python src/rag.py
```

## Part E: AI Customer Care Agent, Tools and Memory

The conversational agent combines order information, refund-risk prediction, compensation calculation, policy retrieval, and conversation memory.

### Agent Tools

| Tool | Purpose |
|---|---|
| `get_order_details` | Retrieves order information |
| `check_delay_compensation` | Calculates eligible delay compensation |
| `predict_refund_risk` | Checks refund-risk probability |
| `search_policy` | Retrieves relevant policy information |

### Agent Workflow

The agent follows a tool-based interaction pattern:

1. Perceive the customer's message.
2. Reason about the required information.
3. Select and execute the appropriate tool.
4. Observe the tool result.
5. Generate a response using the available evidence.

Tool traces help inspect the agent's actions and decisions.

### Conversational Memory

The memory component supports:

- Recent conversation history.
- A bounded context buffer of up to 150 tokens.
- Key-fact retention.
- Semantic retrieval of earlier conversation information.
- Context recall across multiple turns.

### Validation

The project includes eight agent scenarios covering:

- Delayed orders.
- Compensation eligibility.
- Different delay durations.
- Unknown order identifiers.
- Invalid order formats.
- Policy questions.
- Appropriate tool selection.
- Customer-facing responses.

A separate 12-turn memory session checks customer information retention and conversational recall.

### Relevant Source Files

- `src/tools.py`
- `src/agent.py`
- `src/memory.py`
- `src/llm.py`
- `prompts/system_prompt.md`

**Documentation:** `docs/agent_report.md`

### Run Agent Scenario Tests

These are standalone scenario scripts:

```powershell
python -c "import runpy; runpy.run_path('tests/test_agent_scenarios.py')"
```

Run the conversational memory session:

```powershell
python -c "import runpy; runpy.run_path('tests/test_agent_memory_session.py')"
```

## Part F: FastAPI Application and Testing

The project exposes its core functionality through a FastAPI application.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API health |
| POST | `/predict-risk` | Predicts refund risk for an order |
| POST | `/triage` | Classifies a customer support ticket |
| POST | `/ask` | Processes a customer message using the care agent |

### API Documentation Preview

The FastAPI application provides interactive documentation for testing the project's endpoints.

![Swiggy Care Copilot API Documentation](screenshots/swiggy-care-copilot-api.png)

### Run the API

Start the application from the project root:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

`http://127.0.0.1:8000/docs`

The API runs locally unless separately deployed.

### Automated Testing

The API tests cover:

- Health endpoint.
- Valid ticket classification.
- Empty ticket validation.
- Customer-name memory.
- Empty message validation.
- Valid refund-risk prediction.
- Invalid order input validation.

Run the complete test suite:

```powershell
python -m pytest -v
```

### API Documentation and Benchmarking

`docs/api_log.md` records representative API requests and responses, including validation behavior.

Batch prediction results are stored in:

`reports/batch_predictions.csv`

The benchmark compared batch and individual prediction execution. The evaluated 4,000-order batch produced matching predictions against the individual prediction workflow within a maximum absolute difference of 1e-9.

**Documentation:** `docs/api_log.md`

## Installation and Setup

### Requirements

- Python 3.13
- Git
- Windows, Linux, or macOS
- Internet connectivity for initial dependency installation and pretrained model downloads where required

### 1. Clone the Repository

```powershell
git clone https://github.com/SreejaSec/swiggy-care-copilot.git
cd swiggy-care-copilot
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Application

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Visit `http://127.0.0.1:8000/docs` to explore the API.

**Note:** The sentence-embedding workflow may download pretrained model weights on its first execution.

## Model Versioning

Model artifacts are maintained in the `models/` directory.

The model registry documents the available versions and associated model information.

- `model_v1.pkl`
- `model_v2.pkl`
- `model_registry.md`

The registry supports tracking model artifacts and their versions. Model performance should be monitored before replacing a deployed model.

## Monitoring and Retraining Considerations

The following are proposed monitoring signals and operational triggers. They are recommendations for a future deployment, not results from a live production system.

| Monitoring signal | Proposed trigger | Recommended action |
|---|---|---|
| Refund rate | More than 20% relative increase from the preceding four-week baseline | Investigate changes in refund patterns and data quality. |
| Delivery delay distribution | Median or 90th-percentile delay changes by more than 20% from baseline | Check delivery operations and feature distribution drift. |
| Ticket category distribution | Any major category changes by more than 10 percentage points | Investigate new ticket patterns and consider classifier retraining. |
| Model performance | Average Precision or ticket macro-F1 falls by more than 0.05 from its evaluation baseline | Review labelled examples and retrain if justified. |
| Subgroup performance | A material increase in city-tier recall or precision gaps | Investigate subgroup errors and assess mitigation. |

Retraining should be performed only after reviewing data quality, distribution changes, model performance, and subgroup outcomes. A new model version should be evaluated before replacing the existing version.

The current repository provides the modelling and evaluation foundation; continuous production monitoring and automated retraining are not claimed as deployed capabilities.

## Responsible AI and Limitations

The system is designed as a decision-support prototype rather than an autonomous refund approval system.

| Area | Consideration |
|---|---|
| Prediction | Refund-risk scores are estimates, not guaranteed outcomes |
| Compensation | Eligibility should follow the applicable policy |
| Fairness | Group-level evaluation is limited by available sample sizes |
| Overfitting | The training and cross-validation performance gap requires attention |
| Threshold selection | Test-set threshold selection may produce optimistic cost estimates |
| RAG | Retrieval quality depends on policy coverage and embedding similarity |
| Memory | Retrieved context may be incomplete or imperfect |
| Deployment | The API is locally runnable; production deployment is not claimed |

Human review should remain part of consequential refund and customer-care decisions.

## Future Improvements

- Add a dedicated validation dataset for threshold selection.
- Evaluate calibration of refund-risk probabilities.
- Expand fairness evaluation across additional customer groups.
- Improve RAG retrieval and answer-grounding evaluation.
- Add more realistic LLM integration and response evaluation.
- Implement production monitoring and automated retraining workflows.
- Add authentication, logging, and deployment configuration for production use.
- Expand API and agent test coverage.

## Author

**Sreeja Dokala**

M.Sc. Digital Forensics and Information Security

GitHub: [SreejaSec](https://github.com/SreejaSec)

Project Repository: [swiggy-care-copilot](https://github.com/SreejaSec/swiggy-care-copilot)

---

*This project demonstrates an end-to-end applied AI/ML workflow, covering data preparation, customer segmentation, predictive modelling, NLP, RAG, conversational agents, memory, API development, and testing.*