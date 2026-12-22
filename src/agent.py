
import re

from src.text import classify_ticket
from src.tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy
)
from src.llm import build_prompt, mock_llm
from src.memory import Memory


ORDER_PATTERN = re.compile(r"\bORD\d+\b", re.IGNORECASE)

POLICY_KEYWORDS = [
    "policy", "refund", "compensation", "coupon", "promo",
    "mobile number", "registered number", "cancellation",
    "cash on delivery", "cod", "upi", "payment",
    "delivery fee", "gold member", "free delivery",
    "cart page", "app freezes", "refund timeline",
    "two promo codes", "change my number",
    "changing my number"
]

MEMORY_KEYWORDS = [
    "remember", "remind me", "my name", "which order",
    "what did i ask", "earlier", "previously"
]

LATE_KEYWORDS = [
    "late", "delay", "delayed", "compensation",
    "long wait", "arrived after", "very late"
]


def _get_memory(session):
    """Return the Memory object for this conversation session."""

    if isinstance(session, Memory):
        return session

    if isinstance(session, dict):
        if not isinstance(session.get("_memory"), Memory):
            session["_memory"] = Memory()

        return session["_memory"]

    raise TypeError(
        "session must be a Memory object or a dictionary."
    )


def _add_trace(trace, thought, action, action_input, observation):
    """Add one tool execution to the agent trace."""

    trace.append({
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation
    })


def _finish(memory, answer, trace):
    """Store the AI response and return the agent result."""

    memory.add_turn("AI", answer)

    print("Final answer:", answer)

    return {
        "answer": answer,
        "trace": trace
    }


def run_agent(message, session):
    """
    Run the customer-care agent through four stages:
    Perceive, Reason, Act, and Observe.

    Integrates conversation buffer, key facts,
    and vector-based semantic memory.
    """

    trace = []

    memory = _get_memory(session)

    # --------------------------------------------------
    # STAGE 1: PERCEIVE
    # --------------------------------------------------

    raw_message = message if isinstance(message, str) else ""
    message_text = raw_message.strip()
    lower_message = message_text.lower()

    # Store every user turn.
    memory.add_turn("user", raw_message)

    order_matches = ORDER_PATTERN.findall(message_text)
    order_id = order_matches[0].upper() if order_matches else None

    category = None
    confidence = 0.0

    if message_text:
        category, confidence = classify_ticket(message_text)

    facts = memory.key_facts

    print("\n[PERCEIVE]")
    print("Message:", message_text)
    print("Order ID:", order_id)
    print("Ticket category:", category)
    print("Classification confidence:", round(confidence, 4))

    # --------------------------------------------------
    # STAGE 2: REASON
    # --------------------------------------------------

    print("\n[REASON]")

    if not message_text:
        thought = "The message is empty. Refuse without calling tools."
        print("Thought:", thought)

        return _finish(
            memory,
            "I'm sorry, but your message is empty. Please tell me how I can help.",
            trace
        )

    if order_id and not re.fullmatch(r"ORD\d{6}", order_id):
        thought = "The supplied order ID is malformed. Refuse without calling tools."
        print("Thought:", thought)

        return _finish(
            memory,
            "I'm sorry, that order ID is invalid. Please provide an ID in the format ORD followed by six digits.",
            trace
        )

    is_memory_question = any(
        keyword in lower_message for keyword in MEMORY_KEYWORDS
    )

    is_policy_question = any(
        keyword in lower_message for keyword in POLICY_KEYWORDS
    )

    is_late_or_compensation = any(
        keyword in lower_message for keyword in LATE_KEYWORDS
    )

    # Use the last remembered order for relevant follow-up questions.
    if (
        order_id is None
        and is_late_or_compensation
        and not is_memory_question
    ):
        order_id = facts.get("last_order_id")

    thought = (
        "Validate the message, retrieve order information when an order ID "
        "is available, retrieve relevant policy context, and use conversation "
        "memory when the customer asks about previous interactions."
    )

    print("Thought:", thought)

    # --------------------------------------------------
    # STAGE 3: ACT
    # --------------------------------------------------

    print("\n[ACT]")

    observations = []
    policy_chunks = []

    # Retrieve order details and related information.
    if order_id:
        details = get_order_details(order_id)

        _add_trace(
            trace,
            "Retrieve the order record.",
            "get_order_details",
            {"order_id": order_id},
            details
        )

        observations.append(details)

        # Stop immediately if the order does not exist.
        if "error" in details:
            return _finish(
                memory,
                "I'm sorry, but I couldn't find that order in our records. Please check the order ID and try again.",
                trace
            )

        compensation = check_delay_compensation(order_id)

        _add_trace(
            trace,
            "Calculate delivery compensation using policy P01.",
            "check_delay_compensation",
            {"order_id": order_id},
            compensation
        )

        observations.append(compensation)

        risk = predict_refund_risk(order_id)

        _add_trace(
            trace,
            "Predict refund-request risk using the Part B model.",
            "predict_refund_risk",
            {"order_id": order_id},
            risk
        )

        observations.append(risk)

    # Retrieve policy information when needed.
    if is_policy_question:
        policy_result = search_policy(message_text)

        _add_trace(
            trace,
            "Retrieve relevant customer-care policy sections.",
            "search_policy",
            {"query": message_text},
            policy_result
        )

        if isinstance(policy_result, dict):
            policy_chunks = policy_result.get("results", [])

    # Retrieve previous user turns for memory questions.
    recalled_turns = []

    if is_memory_question:
        recalled_turns = [
            item
            for item in memory.recall(message_text, k=3)
            if item.get("turn_number") != memory.user_turn_count
        ][:2]        

    # --------------------------------------------------
    # STAGE 4: OBSERVE
    # --------------------------------------------------

    print("\n[OBSERVE]")

    context_chunks = []

    # Memory questions: prioritize relevant remembered information.
    if is_memory_question:

        # Key facts are useful for direct personal fact questions.
        if any(
            keyword in lower_message
            for keyword in ["my name", "which order", "remind me"]
        ):
            if facts:
                context_chunks.append({
                    "policy_id": "MEMORY",
                    "text": (
                        "[MEMORY] Key facts: "
                        + str(facts)
                    )
                })

        # Semantic recall is useful for questions about earlier turns.
        if recalled_turns:
            recalled_text = "\n".join(
                [
                    (
                        f"Turn {item['turn_number']}: "
                        f"{item['text']} "
                        f"(similarity: {item['score']:.4f})"
                    )
                    for item in recalled_turns
                ]
            )

            recalled_chunk = {
                "policy_id": "MEMORY",
                "text": "[MEMORY] Recalled conversation turns:\n"
                        + recalled_text
            }

            # Put recalled information first when the question
            # asks what the customer discussed earlier.
            if any(
                keyword in lower_message
                for keyword in [
                    "what did i ask",
                    "earlier",
                    "previously"
                ]
            ):
                context_chunks.insert(0, recalled_chunk)
            else:
                context_chunks.append(recalled_chunk)

    # Include order observations when an order was found.
    if observations and "error" not in observations[0]:
        details = observations[0]
        compensation = observations[1]

        order_summary = (
            f"[ORDER_DATA] Order {order_id}: delivered in "
            f"{details['actual_delivery_min']} minutes against a promised "
            f"{details['promised_eta_min']} minutes. "
            f"Delay: {details['delay_min']} minutes. "
            f"Compensation under P01: INR "
            f"{compensation['compensation_inr']}."
        )

        context_chunks.insert(0, {
            "policy_id": "ORDER_DATA",
            "text": order_summary
        })

    # Add retrieved policy chunks after memory/order context.
    context_chunks.extend(policy_chunks)

    # Obtain the recent conversation buffer within the token limit.
    history = memory.history_for_prompt()

    # Include key facts in conversation history.
    if facts:
        history = [
            "[MEMORY] Key facts: " + str(facts)
        ] + history

    prompt = build_prompt(
        query=message_text,
        chunks=context_chunks,
        history=history
    )

    # Generate grounded response.
    if context_chunks:
        answer = mock_llm(prompt)
    elif is_memory_question and facts:
        answer = mock_llm(prompt)
    elif any(word in lower_message for word in ["hi", "hello", "hey"]):
        customer_name = facts.get("customer_name", "there")
        answer = (
            f"Hello {customer_name}! Welcome to Swiggy Care. "
            "How can I help you today?"
        )
    else:
        answer = "I couldn't find relevant information to answer that question."

    return _finish(memory, answer, trace)