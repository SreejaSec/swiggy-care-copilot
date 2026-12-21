# Part E: Care Agent with Tools and Memory

## Task 1: Tool Implementation

Implemented the customer-care tools in `src/tools.py`.

| Tool | Implementation |
|---|---|
| `get_order_details` | Reads order information from `data/processed/orders_clean.csv`. Validates IDs in the format ORD followed by six digits. |
| `check_delay_compensation` | Calculates compensation according to policy P01. |
| `predict_refund_risk` | Uses the Part A feature pipeline and `models/model_v2.pkl` to predict refund risk. |
| `search_policy` | Retrieves the top three relevant policy chunks using the Part D RAG implementation. |

Verified order ORD000266:

- City: Bengaluru
- Payment mode: UPI
- Promised delivery: 30 minutes
- Actual delivery: 134 minutes
- Delay: 104 minutes
- Order value: INR 406
- Membership: Gold
- Compensation: INR 100 under P01
- Refund risk probability: 0.8459
- Risk threshold: 0.20
- High risk: True

Invalid ID and unknown order tests also returned the expected error messages.

## Task 2: Agent Loop

Implemented `run_agent(message, session)` in `src/agent.py`.

The agent follows four stages:

1. **Perceive:** Reads the customer message, extracts an order ID and classifies the ticket.
2. **Reason:** Validates the message and determines which tools are required.
3. **Act:** Calls order lookup, compensation, refund-risk or policy-retrieval tools.
4. **Observe:** Uses tool observations, retrieved policy context and conversation memory to generate the response.

Each trace entry contains:
- `thought`
- `action`
- `action_input`
- `observation`

The final result contains the answer and execution trace.

## Task 3: Input Validation

The following validation cases were tested:

| Input | Expected behaviour | Actual behaviour |
|---|---|---|
| Empty message | No tools called | No tools called |
| Whitespace-only message | No tools called | No tools called |
| ORD00026 | Reject malformed ID without tools | No tools called |
| ORD999999 | Look up once and refuse if not found | Only `get_order_details` called |

The unknown-order response was:

"I'm sorry, but I couldn't find that order in our records. Please check the order ID and try again."

All validation cases passed.

## Task 4: Conversation Memory

Implemented `Memory` in `src/memory.py`.

The memory component contains:

- Conversation buffer storing user and AI turns.
- Key facts for customer name, city and last mentioned order ID.
- Vector memory storing embeddings of user messages.
- Semantic recall using cosine similarity.
- A maximum prompt-history budget of 150 approximate tokens.

The same Sentence Transformer embedding model used by Part D, `all-MiniLM-L6-v2`, is used for vector memory.

Older turns are excluded from the prompt view when the token budget is exceeded. They remain available in vector memory and key facts.

## Task 5: Scripted 12-Turn Conversation

A single session was used for all 12 turns.

| Turn | Customer message | Answer / policy source | Tools called | Buffer tokens | Older turns dropped |
|---:|---|---|---|---:|---|
| 1 | Hi, I am Aarav from Pune. | Greeting using Aarav | None | 20 | No |
| 2 | My order ORD000266 was very late. | Delay 104 minutes; INR 100 compensation | Order, compensation, risk | 51 | No |
| 3 | Will I get any compensation for it? | Remembers ORD000266; INR 100 | Order, compensation, risk, policy | 83 | No |
| 4 | Also what is the refund timeline for UPI? | P02: 2–3 business days | Policy | 145 | No |
| 5 | Can I use two promo codes next time? | P08: only one promo code | Policy | 140 | Yes |
| 6 | How do I change my registered mobile number? | P09: account settings and OTP verification | Policy | 100 | Yes |
| 7 | Do Gold members get free delivery? | P11: free delivery above INR 199 | Policy | 148 | Yes |
| 8 | The app freezes on the cart page. | P10: update app and clear cache | Policy | 143 | Yes |
| 9 | What is the cancellation fee after the restaurant accepts? | P07: 50% cancellation fee | Policy | 111 | Yes |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | P06: COD only up to INR 2,000 | Policy | 113 | Yes |
| 11 | Remind me which order I complained about and what is my name? | Aarav; ORD000266; Pune | None | 139 | Yes |
| 12 | What did I ask earlier about changing my number? | Recalls Turn 6 | Policy search | 124 | Yes |

### Memory verification

**Turn 3 – Remembered order**

The customer did not repeat the order ID. The agent retrieved ORD000266 from key facts and returned the 104-minute delay and INR 100 compensation.

**Turn 11 – Key-fact recall**

The agent returned:

- Customer name: Aarav
- City: Pune
- Last order ID: ORD000266

**Turn 12 – Vector recall**

The agent retrieved these earlier turns:

| Retrieved turn | Message | Similarity |
|---:|---|---:|
| 6 | How do I change my registered mobile number? | 0.5552 |
| 11 | Remind me which order I complained about and what is my name? | 0.3059 |

Turn 6 was the most relevant match.

### Token-limit observations

The maximum configured context budget was 150 approximate tokens.

The highest observed buffer token count was 148. Older turns started dropping from the prompt view at Turn 5. The conversation buffer, key facts and vector memories were retained.

## Task 6: Scenario Testing

Eight scenarios were executed independently, each with a fresh session.

| Scenario | Input order | Actual delay | Expected compensation | Actual compensation | Tools / result |
|---:|---|---:|---:|---:|---|
| 1 | ORD000266 | 104 min | INR 100 | INR 100 | Details, compensation, risk |
| 2 | ORD000047 | 58 min | INR 50 | INR 50 | Details, compensation, risk |
| 3 | ORD000009 | 30 min | INR 50 | INR 50 | Details, compensation, risk |
| 4 | ORD000001 | 29 min | INR 0 | INR 0 | Details, compensation, risk |
| 5 | ORD000002 | 8 min | INR 0 | INR 0 | Details, compensation, risk |
| 6 | ORD999999 | Not found | Not applicable | Not applicable | Only order lookup; polite refusal |
| 7 | ORD00026 | Malformed | Not applicable | Not applicable | No tools called |
| 8 | No order ID; card refund question | Not applicable | Not applicable | Not applicable | Policy search; P02 retrieved |

### Scenario verification

- Scenario 1: 104-minute delay correctly returned INR 100.
- Scenario 2: 58-minute delay correctly returned INR 50.
- Scenario 3: 30-minute delay correctly returned INR 50.
- Scenario 4: 29-minute delay correctly returned INR 0.
- Scenario 5: 8-minute delay correctly returned INR 0.
- Scenario 6: Unknown order was rejected after exactly one lookup.
- Scenario 7: Malformed order ID was rejected without tool execution.
- Scenario 8: Card refund timeline was retrieved from P02 as 5–7 business days.

All eight scenarios matched their expected results.

## Task 7: Single-Agent vs Multi-Agent Architecture

A single-agent architecture is appropriate for this customer-care system because the tasks are closely related.
The agent handles order lookups, delivery compensation, refund-risk prediction, policy retrieval and conversation memory.
These operations share the same customer message, order context and conversation history.
A single agent makes tool selection and execution easier to coordinate.
It also reduces implementation complexity, communication overhead and duplicated context.
A multi-agent design may be useful if the system grows into separate specialised domains.
For example, an Order Agent could handle order data and compensation, while a Policy Agent handles policy questions.
A Memory Agent could manage conversation history and retrieve relevant past interactions.
In that design, agents would exchange structured messages containing the customer query, order ID, tool results and relevant context.

## Conclusion

Part E implements an integrated customer-care agent with tool execution, policy retrieval, input validation and conversation memory.

The 12-turn scripted conversation completed successfully, and all eight scenario tests matched their expected results.
