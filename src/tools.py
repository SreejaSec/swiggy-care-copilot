from pathlib import Path
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import predict_one, RISK_THRESHOLD
from src.rag import retrieve


ORDERS_PATH = ROOT / "data" / "processed" / "orders_clean.csv"


def get_order_details(order_id):
    """
    Retrieve delivery and customer details for a valid order ID.
    Returns an error dictionary for malformed or unknown IDs.
    """

    if not isinstance(order_id, str) or not re.fullmatch(
        r"ORD\d{6}", order_id.strip()
    ):
        return {"error": "Invalid order ID. Expected format: ORD followed by six digits."}

    order_id = order_id.strip()

    try:
        orders = pd.read_csv(ORDERS_PATH)

        matching_orders = orders[
            orders["order_id"].astype(str) == order_id
        ]

        if matching_orders.empty:
            return {"error": f"Order {order_id} was not found."}

        order = matching_orders.iloc[0]

        delay_min = int(
            order["actual_delivery_min"] - order["promised_eta_min"]
        )

        return {
            "order_id": order_id,
            "city": str(order["city"]),
            "payment_mode": str(order["payment_mode"]),
            "promised_eta_min": int(order["promised_eta_min"]),
            "actual_delivery_min": int(order["actual_delivery_min"]),
            "delay_min": delay_min,
            "order_value_inr": float(order["order_value_inr"]),
            "membership_level": str(order["membership_level"])
        }

    except Exception as exc:
        return {"error": f"Could not retrieve order details: {str(exc)}"}


def check_delay_compensation(order_id):
    """
    Calculate delivery compensation according to policy P01.
    60+ minutes: INR 100; 30-59 minutes: INR 50; below 30: INR 0.
    """

    details = get_order_details(order_id)

    if "error" in details:
        return details

    delay = details["delay_min"]

    if delay >= 60:
        compensation = 100
    elif delay >= 30:
        compensation = 50
    else:
        compensation = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": compensation,
        "policy_id": "P01"
    }


def predict_refund_risk(order_id):
    """
    Predict refund-request risk using the Part B model_v2.
    Returns the probability and threshold-based risk classification.
    """

    details = get_order_details(order_id)

    if "error" in details:
        return details

    try:
        orders = pd.read_csv(ORDERS_PATH)

        matching_orders = orders[
            orders["order_id"].astype(str) == order_id.strip()
        ]

        if matching_orders.empty:
            return {"error": f"Order {order_id} was not found."}

        order = matching_orders.iloc[0].to_dict()

        probability = predict_one(order)

        return {
            "order_id": order_id.strip(),
            "refund_risk_probability": probability,
            "risk_threshold": RISK_THRESHOLD,
            "high_risk": probability >= RISK_THRESHOLD
        }

    except Exception as exc:
        return {"error": f"Could not predict refund risk: {str(exc)}"}


def search_policy(query):
    """
    Retrieve the top three relevant policy sections using Part D RAG.
    """

    if not isinstance(query, str) or not query.strip():
        return {"error": "Policy search query cannot be empty."}

    try:
        results = retrieve(query.strip(), k=3)

        return {
            "query": query.strip(),
            "results": results
        }

    except Exception as exc:
        return {"error": f"Policy retrieval failed: {str(exc)}"}