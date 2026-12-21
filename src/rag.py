
from pathlib import Path
import re

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "data" / "raw" / "policies.md"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


# --------------------------------------------------
# TASK 1: CHUNKING
# --------------------------------------------------

def section_chunker(text):

    sections = re.split(
        r"(?=^## P\d{2} - )",
        text,
        flags=re.MULTILINE
    )

    chunks = []

    for section in sections:

        section = section.strip()

        if not section:
            continue

        match = re.match(r"## (P\d{2}) - ", section)

        if match:

            policy_id = match.group(1)

            chunks.append({
                "chunk_id": policy_id,
                "policy_id": policy_id,
                "text": section
            })

    return chunks


def fixed_size_chunker(text, chunk_size=200):

    chunks = []

    for start in range(0, len(text), chunk_size):

        end = min(start + chunk_size, len(text))

        chunk_text = text[start:end]

        chunks.append({
            "chunk_id": f"FIXED_{len(chunks) + 1:03d}",
            "start": start,
            "end": end,
            "text": chunk_text
        })

    return chunks


# --------------------------------------------------
# TASK 2: EMBEDDINGS
# --------------------------------------------------

def cosine_sim(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def embed_chunks(chunks, model):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    assert embeddings.shape[1] == 384, (
        f"Expected 384 dimensions, got {embeddings.shape[1]}"
    )

    return embeddings


def verify_cosine_similarity(embeddings, number_of_pairs=20):

    differences = []

    n = len(embeddings)

    if n < number_of_pairs + 1:
        raise ValueError(
            "Not enough embeddings to test the requested number "
            "of distinct consecutive vector pairs."
        )

    for i in range(number_of_pairs):

        a = embeddings[i]
        b = embeddings[i + 1]

        manual_score = cosine_sim(a, b)

        sklearn_score = cosine_similarity(
            a.reshape(1, -1),
            b.reshape(1, -1)
        )[0][0]

        differences.append(
            abs(manual_score - sklearn_score)
        )

    largest_difference = max(differences)

    assert largest_difference < 1e-6, (
        f"Cosine similarity verification failed: "
        f"{largest_difference}"
    )

    return largest_difference


# --------------------------------------------------
# TASK 1 AND TASK 2 EXECUTION
# --------------------------------------------------

def run_embedding_task():

    handbook = POLICY_PATH.read_text(encoding="utf-8")

    # Task 1: Section chunking
    section_chunks = section_chunker(handbook)

    # Task 1: Fixed-size chunking
    fixed_chunks = fixed_size_chunker(handbook, 200)

    print("=" * 60)
    print("TASK 1: CHUNKING RESULTS")
    print("=" * 60)

    print("\nSection chunks:", len(section_chunks))

    print("\nFixed-size chunks:", len(fixed_chunks))

    # Task 2: Load embedding model
    print("\nLoading sentence embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # Embed section chunks
    print("\nEmbedding section chunks...")

    section_embeddings = embed_chunks(
        section_chunks,
        model
    )

    print(
        "Section embedding shape:",
        section_embeddings.shape
    )

    # Embed fixed-size chunks
    print("\nEmbedding fixed-size chunks...")

    fixed_embeddings = embed_chunks(
        fixed_chunks,
        model
    )

    print(
        "Fixed-size embedding shape:",
        fixed_embeddings.shape
    )

    # Combine both embedding sets for 20 distinct comparisons
    combined_embeddings = np.vstack([
        section_embeddings,
        fixed_embeddings
    ])

    # Verify manual cosine similarity against sklearn
    print("\nVerifying manual cosine similarity...")

    largest_difference = verify_cosine_similarity(
        combined_embeddings,
        number_of_pairs=20
    )

    print(
        "Combined embedding shape:",
        combined_embeddings.shape
    )

    print("Vector pairs tested: 20")

    print(
        "Largest absolute difference:",
        f"{largest_difference:.12f}"
    )

    print("\nAll Task 2 checks passed.")



# --------------------------------------------------
# TASK 3: PERSIST SECTION-CHUNK STORE AND RETRIEVAL
# --------------------------------------------------

import json

STORE_PATH = ROOT / "data" / "processed" / "policy_embedding_store.json"


def save_section_store(chunks, embeddings, store_path=STORE_PATH):

    store_path.parent.mkdir(parents=True, exist_ok=True)

    store = []

    for chunk, embedding in zip(chunks, embeddings):

        store.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "embedding": embedding.tolist()
        })

    with open(store_path, "w", encoding="utf-8") as file:
        json.dump(store, file, indent=4)

    print(f"Section embedding store saved: {store_path}")
    print(f"Stored chunks: {len(store)}")

    return store


def load_section_store(store_path=STORE_PATH):

    with open(store_path, "r", encoding="utf-8") as file:
        return json.load(file)


def retrieve(query, k=3, store=None):

    if store is None:
        store = load_section_store()

    if not store:
        return []

    if k <= 0:
        return []

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    )

    results = []

    for chunk in store:

        chunk_embedding = np.asarray(
            chunk["embedding"],
            dtype=float
        )

        score = cosine_sim(
            query_embedding,
            chunk_embedding
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:k]


def run_task3():

    handbook = POLICY_PATH.read_text(encoding="utf-8")

    section_chunks = section_chunker(handbook)

    print("\nLoading sentence embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("\nGenerating section embeddings...")

    section_embeddings = embed_chunks(
        section_chunks,
        model
    )

    store = save_section_store(
        section_chunks,
        section_embeddings
    )

    print("\nTesting semantic retrieval...")

    test_query = "My order arrived 45 minutes late. What compensation will I receive?"

    results = retrieve(
        test_query,
        k=3,
        store=store
    )

    print("\nQuery:", test_query)
    print("\nTop 3 retrieved policies:")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print("Policy ID:", result["policy_id"])
        print("Chunk ID:", result["chunk_id"])
        print("Similarity Score:", round(result["score"], 6))
        print("Text:", result["text"][:200])

    assert len(store) == 12
    assert len(results) == 3

    scores = [item["score"] for item in results]

    assert scores == sorted(scores, reverse=True)

    print("\nTask 3 checks passed.")


# --------------------------------------------------
# TASK 4: EVALUATE RETRIEVAL
# --------------------------------------------------

EVALUATION_QUESTIONS = [
    {
        "id": 1,
        "question": "My food reached after an hour, do I get anything for the wait?",
        "correct_policy": "P01"
    },
    {
        "id": 2,
        "question": "How long until the money is back in my bank account after cancelling?",
        "correct_policy": "P02"
    },
    {
        "id": 3,
        "question": "They forgot to include my raita",
        "correct_policy": "P03"
    },
    {
        "id": 4,
        "question": "The biryani was stone cold and soggy when it arrived",
        "correct_policy": "P04"
    },
    {
        "id": 5,
        "question": "Amount debited from my UPI but the order did not go through",
        "correct_policy": "P05"
    },
    {
        "id": 6,
        "question": "Can I pay by cash for a 3000 rupee order?",
        "correct_policy": "P06"
    },
    {
        "id": 7,
        "question": "I changed my mind right after placing the order, any charge?",
        "correct_policy": "P07"
    },
    {
        "id": 8,
        "question": "Can I use two coupons together?",
        "correct_policy": "P08"
    },
    {
        "id": 9,
        "question": "I got a new SIM and need to update my registered number",
        "correct_policy": "P09"
    },
    {
        "id": 10,
        "question": "The app freezes whenever I open the cart",
        "correct_policy": "P10"
    },
    {
        "id": 11,
        "question": "Do Gold members pay delivery fee on small orders?",
        "correct_policy": "P11"
    },
    {
        "id": 12,
        "question": "Nobody solved my issue for three days, who do I talk to?",
        "correct_policy": "P12"
    }
]


def get_policy_ranges(handbook):

    matches = list(
        re.finditer(
            r"^## (P\d{2}) - ",
            handbook,
            flags=re.MULTILINE
        )
    )

    policy_ranges = {}

    for i, match in enumerate(matches):

        start = match.start()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(handbook)

        policy_ranges[match.group(1)] = (start, end)

    return policy_ranges


def get_overlapping_policies(chunk, policy_ranges):

    chunk_start = chunk["start"]
    chunk_end = chunk["end"]

    overlapping = []

    for policy_id, (policy_start, policy_end) in policy_ranges.items():

        overlap_start = max(chunk_start, policy_start)
        overlap_end = min(chunk_end, policy_end)

        if overlap_start < overlap_end:
            overlapping.append(policy_id)

    return overlapping


def keyword_tokens(text):

    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())

    return [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]


def keyword_retrieve(query, chunks, k=3):

    query_words = set(keyword_tokens(query))

    results = []

    for chunk in chunks:

        chunk_words = set(keyword_tokens(chunk["text"]))

        score = len(query_words.intersection(chunk_words))

        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:k]


def evaluate_retrieval():

    handbook = POLICY_PATH.read_text(encoding="utf-8")

    section_chunks = section_chunker(handbook)

    fixed_chunks = fixed_size_chunker(handbook, 200)

    policy_ranges = get_policy_ranges(handbook)

    print("\nLoading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    section_embeddings = embed_chunks(section_chunks, model)

    fixed_embeddings = embed_chunks(fixed_chunks, model)

    # Build section store
    section_store = []

    for chunk, embedding in zip(section_chunks, section_embeddings):

        section_store.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "embedding": embedding.tolist()
        })

    # Build fixed-size store
    fixed_store = []

    for chunk, embedding in zip(fixed_chunks, fixed_embeddings):

        fixed_store.append({
            "chunk_id": chunk["chunk_id"],
            "start": chunk["start"],
            "end": chunk["end"],
            "text": chunk["text"],
            "embedding": embedding.tolist()
        })

    results_table = []

    section_hit1 = 0
    section_hit3 = 0

    fixed_hit1 = 0
    fixed_hit3 = 0

    keyword_hit1 = 0
    keyword_hit3 = 0

    for item in EVALUATION_QUESTIONS:

        query = item["question"]
        correct = item["correct_policy"]

        # Section semantic retrieval
        section_results = retrieve(
            query,
            k=3,
            store=section_store
        )

        section_top1 = section_results[0]["policy_id"]

        section_top3 = [
            result["policy_id"]
            for result in section_results
        ]

        if section_top1 == correct:
            section_hit1 += 1

        if correct in section_top3:
            section_hit3 += 1

        # Fixed-size semantic retrieval
        query_embedding = model.encode(
            query,
            convert_to_numpy=True
        )

        fixed_results = []

        for chunk in fixed_store:

            score = cosine_sim(
                query_embedding,
                np.asarray(chunk["embedding"])
            )

            fixed_results.append({
                "chunk_id": chunk["chunk_id"],
                "start": chunk["start"],
                "end": chunk["end"],
                "text": chunk["text"],
                "score": score
            })

        fixed_results.sort(
            key=lambda result: result["score"],
            reverse=True
        )

        fixed_top3 = fixed_results[:3]

        fixed_policy_top3 = []

        for result in fixed_top3:

            original_chunk = next(
                chunk for chunk in fixed_chunks
                if chunk["chunk_id"] == result["chunk_id"]
            )

            overlapping = get_overlapping_policies(
                original_chunk,
                policy_ranges
            )

            fixed_policy_top3.append(overlapping)

        fixed_top1_chunk = next(
            chunk for chunk in fixed_chunks
            if chunk["chunk_id"] == fixed_results[0]["chunk_id"]
        )

        fixed_top1_policies = get_overlapping_policies(
            fixed_top1_chunk,
            policy_ranges
        )

        if correct in fixed_top1_policies:
            fixed_hit1 += 1

        if any(
            correct in policies
            for policies in fixed_policy_top3
        ):
            fixed_hit3 += 1

        # Keyword baseline on section chunks
        keyword_results = keyword_retrieve(
            query,
            section_chunks,
            k=3
        )

        keyword_top1 = keyword_results[0]["policy_id"]

        keyword_top3 = [
            result["policy_id"]
            for result in keyword_results
        ]

        if keyword_top1 == correct:
            keyword_hit1 += 1

        if correct in keyword_top3:
            keyword_hit3 += 1

        results_table.append({
            "question_id": item["id"],
            "question": query,
            "correct": correct,
            "section_top1": section_top1,
            "fixed_top1": fixed_results[0]["chunk_id"],
            "fixed_top1_policies": fixed_top1_policies,
            "keyword_top1": keyword_top1
        })

    # Print question-level results
    print("\n" + "=" * 110)
    print("TASK 4: RETRIEVAL EVALUATION")
    print("=" * 110)

    print(
        f"{'Q':<4}"
        f"{'Correct':<12}"
        f"{'Section Top-1':<18}"
        f"{'Fixed Top-1':<18}"
        f"{'Keyword Top-1':<18}"
        f"Question"
    )

    print("-" * 110)

    for result in results_table:

        print(
            f"{result['question_id']:<4}"
            f"{result['correct']:<12}"
            f"{result['section_top1']:<18}"
            f"{result['fixed_top1']:<18}"
            f"{result['keyword_top1']:<18}"
            f"{result['question']}"
        )

    # Print hit metrics
    print("\n" + "=" * 70)
    print("RETRIEVAL METRICS")
    print("=" * 70)

    methods = [
        ("Section semantic", section_hit1, section_hit3),
        ("Fixed-size semantic", fixed_hit1, fixed_hit3),
        ("Keyword baseline", keyword_hit1, keyword_hit3)
    ]

    print(
        f"{'Method':<25}"
        f"{'Hit@1':<18}"
        f"{'Hit@3':<18}"
    )

    for name, hit1, hit3 in methods:

        print(
            f"{name:<25}"
            f"{hit1}/12 ({hit1 / 12 * 100:.2f}%)"
            f"{'':<3}"
            f"{hit3}/12 ({hit3 / 12 * 100:.2f}%)"
        )

    print("\nTask 4 evaluation completed.")

    return results_table


if __name__ == "__main__":
    evaluate_retrieval()