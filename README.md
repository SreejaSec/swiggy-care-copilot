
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