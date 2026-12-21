import math
from collections import Counter
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import SnowballStemmer


# English stop words
STOP_WORDS = set(ENGLISH_STOP_WORDS)

# Snowball stemmer
stemmer = SnowballStemmer("english")


def clean_text(s):
    """
    Clean ticket text by:
    1. Lowercasing
    2. Removing URLs
    3. Removing user mentions
    4. Removing hashtags
    5. Removing order references
    6. Removing punctuation and digits
    7. Tokenising into words
    """

    if not isinstance(s, str):
        return ""

    # 1. Lowercase
    text = s.lower()

    # 2. Remove web addresses
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # 3. Remove user mentions
    text = re.sub(r"@\w+", " ", text)

    # 4. Remove order references such as order #ord000123
    text = re.sub(r"\border\s*#?\s*ord\d+\b", " ", text)

    # Also remove standalone order IDs
    text = re.sub(r"\bord\d+\b", " ", text)

    # 5. Remove hashtags
    text = re.sub(r"#\w+", " ", text)

    # 6. Remove punctuation and digits
    text = re.sub(r"[^a-z\s]", " ", text)

    # 7. Tokenise into words
    tokens = re.findall(r"\b[a-z]+\b", text)

    return " ".join(tokens)


def preprocess(s):
    """
    Apply clean_text, remove stop words,
    and stem the remaining words.
    """

    cleaned = clean_text(s)

    tokens = cleaned.split()

    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in STOP_WORDS
    ]

    return " ".join(tokens)

def tfidf_manual(corpus, doc_index, term):
    """
    Calculate TF-IDF manually.

    TF = count of term in document / total terms in document
    IDF = log(total documents / documents containing term)
    """

    documents = [doc.split() for doc in corpus]

    total_documents = len(documents)

    if doc_index < 0 or doc_index >= total_documents:
        raise IndexError("Invalid document index.")

    document = documents[doc_index]

    term_count = document.count(term)
    total_terms = len(document)

    if total_terms == 0 or term_count == 0:
        return 0.0

    document_frequency = sum(
        1 for doc in documents if term in doc
    )

    term_frequency = term_count / total_terms

    inverse_document_frequency = math.log(
        total_documents / document_frequency
    )

    return term_frequency * inverse_document_frequency

# Cache the selected ticket classifier so models load only once
_ticket_model_cache = None


def classify_ticket(text):
    """
    Classify a ticket using the trained PyTorch MLP
    and all-MiniLM-L6-v2 sentence embeddings.

    Returns:
        (predicted_category, confidence)
    """
    global _ticket_model_cache

    import torch
    import torch.nn as nn
    from pathlib import Path
    from sentence_transformers import SentenceTransformer

    # Load models only on the first call
    if _ticket_model_cache is None:

        root = Path(__file__).resolve().parents[1]

        checkpoint = torch.load(
            root / "models" / "ticket_mlp_v1.pt",
            map_location="cpu",
            weights_only=False
        )

        class TicketMLP(nn.Module):

            def __init__(self, input_dim, num_classes):
                super().__init__()

                self.network = nn.Sequential(
                    nn.Linear(input_dim, 128),
                    nn.ReLU(),
                    nn.Dropout(p=0.30),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(p=0.20),
                    nn.Linear(64, num_classes)
                )

            def forward(self, x):
                return self.network(x)

        classifier = TicketMLP(
            checkpoint["input_dim"],
            checkpoint["num_classes"]
        )

        classifier.load_state_dict(
            checkpoint["model_state_dict"]
        )

        classifier.eval()

        sentence_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        labels = checkpoint["labels"]

        _ticket_model_cache = (
            sentence_model,
            classifier,
            labels
        )

    sentence_model, classifier, labels = _ticket_model_cache

    # Light cleaning without stemming
    cleaned_text = clean_text(text)

    # Generate 384-dimensional sentence embedding
    embedding = sentence_model.encode(
        [cleaned_text],
        convert_to_numpy=True
    )

    input_tensor = torch.tensor(
        embedding,
        dtype=torch.float32
    )

    # Predict category and confidence
    classifier.eval()

    with torch.no_grad():
        logits = classifier(input_tensor)
        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    predicted_category = labels[predicted_index.item()]

    return predicted_category, float(confidence.item())
