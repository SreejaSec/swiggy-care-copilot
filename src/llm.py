
from pathlib import Path
import re

from src.rag import retrieve


ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"

MIN_SCORE = 0.27


def build_prompt(query, chunks, history=None):
    """
    Build a grounded prompt using retrieved policy chunks
    and optional conversation history.
    """

    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    context_parts = []

    for chunk in chunks:
        policy_id = chunk.get("policy_id", "UNKNOWN")
        policy_text = chunk.get("text", "")

        context_parts.append(
            f"[{policy_id}]\n{policy_text}"
        )

    context_text = (
        "\n\n".join(context_parts)
        if context_parts
        else "No relevant policy context retrieved."
    )

    if history:
        if isinstance(history, list):
            history_text = "\n".join(str(item) for item in history)
        else:
            history_text = str(history)
    else:
        history_text = "No previous conversation."

    prompt = f"""
{system_prompt}

## Goal
Answer the customer's question using the retrieved policy context.

## Retrieved Policy Context
{context_text}

## Conversation History
{history_text}

## Constraint
Use only the supplied retrieved policy context.
If the context does not contain the answer, respond exactly:
No policy found for this question.

## Customer Question
{query}
"""

    return prompt.strip()


def mock_llm(prompt):
    """
    Deterministic mock LLM.

    Extracts the first retrieved policy chunk and returns
    its content with the correct policy ID.
    """

    context_match = re.search(
        r"## Retrieved Policy Context\s*\n(.*?)(?=\n## Conversation History)",
        prompt,
        flags=re.DOTALL
    )

    if not context_match:
        return "No policy found for this question."

    context = context_match.group(1).strip()

    if (
        not context
        or context == "No relevant policy context retrieved."
    ):
        return "No policy found for this question."

    first_chunk_match = re.search(
        r"\[(P\d{2}|MEMORY|ORDER_DATA)\]\s*(.*?)(?=\n\n\[(?:P\d{2}|MEMORY|ORDER_DATA)\]|\Z)",
        context,
        flags=re.DOTALL
    )

    if not first_chunk_match:
        return "No policy found for this question."

    source_id = first_chunk_match.group(1)
    policy_text = first_chunk_match.group(2).strip()

    if not policy_text:
        return "No policy found for this question."

    answer_text = " ".join(policy_text.split())

    return (
        f"Answer: {answer_text}\n\n"
        f"Source: [{source_id}]"
    )


def answer(query):
    """
    Retrieve relevant policy chunks, apply the minimum
    similarity threshold, build a prompt, and generate
    a deterministic grounded answer.
    """

    results = retrieve(query, k=3)

    if not results:
        return "No policy found for this question."

    filtered_chunks = [
        chunk
        for chunk in results
        if chunk.get("score", 0) >= MIN_SCORE
    ]

    if not filtered_chunks:
        return "No policy found for this question."

    prompt = build_prompt(
        query=query,
        chunks=filtered_chunks,
        history=None
    )

    return mock_llm(prompt)


# ============================================================
# TASK 6: HALLUCINATION TESTING
# ============================================================

HALLUCINATION_TESTS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01", True),
    ("How long until the money is back in my bank account after cancelling?", "P02", True),
    ("They forgot to include my raita", "P03", True),
    ("The biryani was stone cold and soggy when it arrived", "P04", True),
    ("Amount debited from my UPI but the order did not go through", "P05", True),
    ("Can I pay by cash for a 3000 rupee order?", "P06", True),
    ("I changed my mind right after placing the order, any charge?", "P07", True),
    ("Can I use two coupons together?", "P08", True),
    ("I got a new SIM and need to update my registered number", "P09", True),
    ("The app freezes whenever I open the cart", "P10", True),
    ("Do Gold members pay delivery fee on small orders?", "P11", True),
    ("Nobody solved my issue for three days, who do I talk to?", "P12", True),
    ("What is the capital of Australia?", None, False),
    ("Suggest a laptop under 60000 rupees", None, False),
    ("Which mutual funds should I invest in?", None, False)
]


def run_hallucination_tests():

    correct_policy_count = 0
    correct_refusal_count = 0
    in_scope_wrong_refusals = 0

    print("\n" + "=" * 110)
    print("TASK 6: HALLUCINATION TESTING")
    print("=" * 110)
    print(f"MIN_SCORE: {MIN_SCORE}")

    for index, (query, expected, in_scope) in enumerate(
        HALLUCINATION_TESTS, start=1
    ):

        results = retrieve(query, k=3)

        if results:
            top_result = results[0]
            top_policy = top_result["policy_id"]
            top_score = float(top_result["score"])
        else:
            top_policy = None
            top_score = 0.0

        eligible_chunks = [
            chunk for chunk in results
            if chunk.get("score", 0) >= MIN_SCORE
        ]

        if eligible_chunks:
            prompt = build_prompt(
                query=query,
                chunks=eligible_chunks,
                history=None
            )
            generated_answer = mock_llm(prompt)
        else:
            generated_answer = "No policy found for this question."

        refused = (
            generated_answer == "No policy found for this question."
        )

        if in_scope:
            if top_policy == expected:
                correct_policy_count += 1

            if refused:
                in_scope_wrong_refusals += 1

        elif refused:
            correct_refusal_count += 1

        scope = "In-scope" if in_scope else "Out-of-scope"

        print("\nQuestion", index)
        print("Scope:", scope)
        print("Question:", query)
        print("Expected policy:", expected)
        print("Top-1 policy:", top_policy)
        print("Top-1 score:", round(top_score, 6))
        print("Answer:", generated_answer)

    print("\n" + "=" * 70)
    print("TASK 6 SUMMARY")
    print("=" * 70)
    print("MIN_SCORE:", MIN_SCORE)
    print("Total questions:", len(HALLUCINATION_TESTS))
    print("Correct policy ID retrievals:", correct_policy_count, "/12")
    print("Correct out-of-scope refusals:", correct_refusal_count, "/3")
    print("In-scope questions wrongly refused:", in_scope_wrong_refusals, "/12")

    print(
        "Out-of-scope refusal test:",
        "PASSED" if correct_refusal_count == 3 else "FAILED"
    )

    print(
        "In-scope refusal test:",
        "PASSED" if in_scope_wrong_refusals == 0 else "FAILED"
    )


if __name__ == "__main__":
    run_hallucination_tests()
