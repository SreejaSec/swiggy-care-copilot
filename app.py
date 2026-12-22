
from typing import Dict
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import predict_one, RISK_THRESHOLD, load_model
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory


app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Refund risk prediction, ticket triage and customer care agent",
    version="1.0.0"
)

# One memory instance per conversation session
sessions: Dict[str, Memory] = {}


class OrderInput(BaseModel):
    order_id: str
    customer_id: str
    order_date: str
    order_hour: int
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float
    customer_age: float
    customer_tenure_days: int
    orders_last_90d: int
    avg_order_value_inr: float
    refund_requested: int
    is_high_value_order: bool


class TriageInput(BaseModel):
    text: str = Field(min_length=1)


class AskInput(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


@app.get("/health")
def health():
    try:
        load_model("v2")
        model_status = "loaded"
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {str(exc)}"
        )

    return {
        "status": "healthy",
        "model_version": "v2",
        "model_status": model_status,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    try:
        order_data = order.model_dump()

        probability = predict_one(order_data)

        return {
            "order_id": order.order_id,
            "refund_risk_probability": probability,
            "risk_threshold": RISK_THRESHOLD,
            "high_risk": probability >= RISK_THRESHOLD
        }

    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/triage")
def triage(ticket: TriageInput):
    try:
        category, confidence = classify_ticket(ticket.text)

        return {
            "text": ticket.text,
            "category": category,
            "confidence": confidence
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask")
def ask(request: AskInput):
    try:
        session_id = request.session_id

        if session_id not in sessions:
            sessions[session_id] = Memory()

        memory = sessions[session_id]

        result = run_agent(
            request.message,
            memory
        )

        return {
            "session_id": session_id,
            "answer": result["answer"],
            "trace": result["trace"]
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
