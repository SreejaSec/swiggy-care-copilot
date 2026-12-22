# Part F: API Log and Batch vs Real-Time Benchmark

## 1. API startup

The FastAPI application was started locally using:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Swagger UI: `http://127.0.0.1:8000/docs`

The API exposes the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Checks API and model availability |
| POST | `/predict-risk` | Predicts refund risk for an order |
| POST | `/triage` | Classifies a customer support ticket |
| POST | `/ask` | Runs the customer-care agent with session memory |

## 2. API request and response tests

All examples below were executed against the locally running FastAPI server. Response times are measured client-side round-trip times.

### 2.1 Refund-risk prediction: POST /predict-risk

#### Test 1: Valid order – high-risk prediction

**HTTP status:** 200  
**Response time:** 805.06 ms

Request:

```json
{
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
  "is_high_value_order": true
}
```

Response:

```json
{
  "order_id": "ORD001627",
  "refund_risk_probability": 0.2565704882144928,
  "risk_threshold": 0.2,
  "high_risk": true
}
```

#### Test 2: Valid order – low-risk prediction

**HTTP status:** 200  
**Response time:** 150.06 ms

Request:

```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "refund_requested": 0,
  "is_high_value_order": false
}
```

Response:

```json
{
  "order_id": "ORD001259",
  "refund_risk_probability": 0.03397512063384056,
  "risk_threshold": 0.2,
  "high_risk": false
}
```

#### Test 3: Invalid order – zero items

**HTTP status:** 422  
**Response time:** 17.30 ms

Request:

```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "refund_requested": 0,
  "is_high_value_order": false
}
```

Response:

```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": ["body", "items_count"],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {"gt": 0}
    }
  ]
}
```

The API correctly rejected the invalid order because `items_count` must be greater than zero.

### 2.2 Ticket classification: POST /triage

#### Test 1: Refund status query

**HTTP status:** 200  
**Response time:** 611.26 ms

Request:

```json
{
  "text": "My UPI refund has not arrived yet. Please check its status."
}
```

Response:

```json
{
  "text": "My UPI refund has not arrived yet. Please check its status.",
  "category": "refund_status",
  "confidence": 0.8502469658851624
}
```

#### Test 2: Application issue

**HTTP status:** 200  
**Response time:** 67.24 ms

Request:

```json
{
  "text": "The app keeps crashing when I open my cart."
}
```

Response:

```json
{
  "text": "The app keeps crashing when I open my cart.",
  "category": "app_or_account",
  "confidence": 0.9972041845321655
}
```

#### Test 3: Invalid empty ticket

**HTTP status:** 422  
**Response time:** 8.13 ms

Request:

```json
{
  "text": ""
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "text"],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {"min_length": 1}
    }
  ]
}
```

The API correctly rejected the empty ticket text.

### 2.3 Customer-care agent: POST /ask

#### Test 1: Introduce customer and store memory

**HTTP status:** 200  
**Response time:** 2312.63 ms

Request:

```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "api-log-test"
}
```

Response:

```json
{
  "session_id": "api-log-test",
  "answer": "Hello Aarav! Welcome to Swiggy Care. How can I help you today?",
  "trace": []
}
```

#### Test 2: Retrieve information from previous conversation

**HTTP status:** 200  
**Response time:** 115.77 ms

Request:

```json
{
  "message": "What is my name and which city am I from?",
  "session_id": "api-log-test"
}
```

Response:

```json
{
  "session_id": "api-log-test",
  "answer": "Answer: [MEMORY] Key facts: {'customer_name': 'Aarav', 'city': 'Pune'}\n\nSource: [MEMORY]",
  "trace": []
}
```

The agent successfully retrieved the customer's name and city from the same session's memory.

#### Test 3: Invalid empty message

**HTTP status:** 422  
**Response time:** 6.99 ms

Request:

```json
{
  "message": "",
  "session_id": "api-log-test"
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "message"],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {"min_length": 1}
    }
  ]
}
```

The API correctly rejected the empty message.

## 3. API response-time summary

The following measurements are individual client-side observations, not repeated-request averages.

| Endpoint | Test | HTTP status | Response time |
|---|---|---:|---:|
| `/predict-risk` | Valid order 1 | 200 | 805.06 ms |
| `/predict-risk` | Valid order 2 | 200 | 150.06 ms |
| `/predict-risk` | Invalid order | 422 | 17.30 ms |
| `/triage` | Valid ticket 1 | 200 | 611.26 ms |
| `/triage` | Valid ticket 2 | 200 | 67.24 ms |
| `/triage` | Invalid ticket | 422 | 8.13 ms |
| `/ask` | New customer session | 200 | 2312.63 ms |
| `/ask` | Memory retrieval | 200 | 115.77 ms |
| `/ask` | Invalid message | 422 | 6.99 ms |

The first valid requests can take longer because of model loading, initialization, and first-request overhead.

## 4. Batch versus real-time prediction

The refund-risk prediction pipeline supports two execution modes.

### Real-time prediction

`predict_one(order_dict)` predicts the refund risk of a single order.

It is suitable for individual customer orders when an immediate prediction is required.

### Batch prediction

`predict_batch(input_csv, output_csv)` loads the model once, processes the complete input dataset, and writes the prediction results to a CSV file.

It is suitable for offline analysis, bulk risk screening, and periodic reporting.

### Benchmark environment and results

The benchmark was executed on 4,000 cleaned orders.

| Measurement | Result |
|---|---:|
| Number of orders | 4,000 |
| Number of individual predictions measured | 100 |
| Total time for 100 `predict_one` calls | 10.5453 seconds |
| Average time per `predict_one` call | 105.45 ms |
| Total `predict_batch` time for 4,000 orders | 0.1737 seconds |
| Average batch processing time per order | 0.0434 ms |
| Number of predictions compared | 20 |
| Maximum absolute prediction difference | 0.000000000000 |
| Prediction agreement within 1e-9 | True |

The batch prediction output was saved to:

`reports/batch_predictions.csv`

### Prediction consistency test

Twenty predictions from the batch pipeline were compared with predictions generated individually using `predict_one()`.

All 20 predictions matched within the required tolerance of 1e-9.

This confirms that the batch and real-time prediction paths produce consistent probabilities for the tested records.

### Batch versus real-time use cases

- Real-time prediction is appropriate when a customer-care agent needs an immediate refund-risk estimate for one order.
- Batch prediction is appropriate for analysing thousands of historical orders.
- Batch processing is useful for periodic reporting and identifying potentially high-risk orders.
- Both modes use the same trained model and risk threshold to maintain prediction consistency.

## 5. Conclusion

The FastAPI application successfully exposes refund-risk prediction, ticket classification, and the customer-care agent through separate endpoints.

All nine API test cases were executed successfully in the sense that valid inputs returned HTTP 200 and invalid inputs were rejected with HTTP 422.

The session-memory test demonstrated that customer information can be retrieved across requests using the same session ID.

The batch benchmark processed 4,000 orders in 0.1737 seconds, and the 20-record consistency test confirmed agreement with individual predictions within the required tolerance.
