
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_version"] == "v2"


def test_triage_valid_ticket():
    response = client.post(
        "/triage",
        json={"text": "My UPI refund has not arrived yet."}
    )

    assert response.status_code == 200
    assert response.json()["category"] == "refund_status"
    assert 0 <= response.json()["confidence"] <= 1


def test_triage_rejects_empty_ticket():
    response = client.post(
        "/triage",
        json={"text": ""}
    )

    assert response.status_code == 422


def test_ask_remembers_customer_name():
    session_id = "pytest-memory-test"

    first = client.post(
        "/ask",
        json={
            "message": "Hi, I am Aarav from Pune.",
            "session_id": session_id
        }
    )

    second = client.post(
        "/ask",
        json={
            "message": "What is my name and which city am I from?",
            "session_id": session_id
        }
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert "Aarav" in second.json()["answer"]
    assert "Pune" in second.json()["answer"]


def test_ask_rejects_empty_message():
    response = client.post(
        "/ask",
        json={"message": "", "session_id": "pytest-invalid"}
    )

    assert response.status_code == 422

def test_predict_risk_valid_order():
    order = {
        "order_id": "ORD001627",
        "customer_id": "C0878",
        "order_date": "2026-03-16",
        "order_hour": 22,
        "city": "Mumbai",
        "city_tier": "Metro",
        "cuisine_category": "Biryani",
        "membership_level": "Silver",
        "payment_mode": "UPI",
        "weather": "Clear",
        "items_count": 4,
        "order_value_inr": 864,
        "delivery_distance_km": 3.0,
        "promised_eta_min": 33,
        "actual_delivery_min": 57,
        "restaurant_rating": 3.4,
        "customer_age": 29.0,
        "customer_tenure_days": 654,
        "orders_last_90d": 4,
        "avg_order_value_inr": 766,
        "refund_requested": 0,
        "is_high_value_order": True
    }

    response = client.post("/predict-risk", json=order)

    assert response.status_code == 200
    assert response.json()["order_id"] == "ORD001627"
    assert 0 <= response.json()["refund_risk_probability"] <= 1
    assert response.json()["risk_threshold"] == 0.2
    assert isinstance(response.json()["high_risk"], bool)


def test_predict_risk_rejects_zero_items():
    order = {
        "order_id": "ORD001627",
        "customer_id": "C0878",
        "order_date": "2026-03-16",
        "order_hour": 22,
        "city": "Mumbai",
        "city_tier": "Metro",
        "cuisine_category": "Biryani",
        "membership_level": "Silver",
        "payment_mode": "UPI",
        "weather": "Clear",
        "items_count": 0,
        "order_value_inr": 864,
        "delivery_distance_km": 3.0,
        "promised_eta_min": 33,
        "actual_delivery_min": 57,
        "restaurant_rating": 3.4,
        "customer_age": 29.0,
        "customer_tenure_days": 654,
        "orders_last_90d": 4,
        "avg_order_value_inr": 766,
        "refund_requested": 0,
        "is_high_value_order": True
    }

    response = client.post("/predict-risk", json=order)

    assert response.status_code == 422
