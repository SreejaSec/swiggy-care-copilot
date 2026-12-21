
import re

from sentence_transformers import SentenceTransformer

from src.rag import cosine_sim, EMBEDDING_MODEL_NAME


MAX_CONTEXT_TOKENS = 150


class Memory:
    """
    Store conversation history, key facts, and semantic memories.

    The conversation buffer retains every turn.
    The prompt history is limited to approximately 150 words.
    User turns are embedded for semantic recall.
    """

    def __init__(self):
        self.buffer = []
        self.key_facts = {}

        self.vector_memories = []
        self.user_turn_count = 0

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

        self.last_buffer_tokens = 0
        self.older_turns_dropped = False

    def add_turn(self, role, text):
        """
        Add a user or AI turn to the conversation buffer.

        User turns also update key facts and vector memory.
        """

        if role not in ("user", "AI"):
            raise ValueError("Role must be 'user' or 'AI'.")

        if not isinstance(text, str):
            text = str(text)

        self.buffer.append({
            "role": role,
            "text": text
        })

        if role == "user":
            self.user_turn_count += 1
            self._update_key_facts(text)
            self._store_vector_memory(text)

    def _update_key_facts(self, text):
        """
        Extract customer name, city, and most recent order ID.
        """

        # Extract name without accidentally including "from".
        name_match = re.search(
            r"\b(?:I am|My name is)\s+(.+?)(?=\s+from\b|[.,!?]|$)",
            text,
            flags=re.IGNORECASE
        )

        if name_match:
            self.key_facts["customer_name"] = (
                name_match.group(1).strip()
            )

        # Extract city.
        city_match = re.search(
            r"\bfrom\s+([A-Za-z]+(?:\s+[A-Za-z]+)*)",
            text,
            flags=re.IGNORECASE
        )

        if city_match:
            self.key_facts["city"] = city_match.group(1).strip()

        # Extract the latest valid order ID.
        order_matches = re.findall(
            r"\bORD\d{6}\b",
            text,
            flags=re.IGNORECASE
        )

        if order_matches:
            self.key_facts["last_order_id"] = (
                order_matches[-1].upper()
            )

    def _store_vector_memory(self, text):
        """
        Embed and store a user turn with its turn number.
        """

        embedding = self.embedding_model.encode(
            text,
            convert_to_numpy=True
        )

        self.vector_memories.append({
            "turn_number": self.user_turn_count,
            "text": text,
            "embedding": embedding
        })

    def recall(self, query, k=2):
        """
        Return the k most similar previous user turns
        using cosine similarity.
        """

        if not isinstance(query, str) or not query.strip():
            return []

        if k <= 0 or not self.vector_memories:
            return []

        query_embedding = self.embedding_model.encode(
            query.strip(),
            convert_to_numpy=True
        )

        results = []

        for memory in self.vector_memories:
            score = cosine_sim(
                query_embedding,
                memory["embedding"]
            )

            results.append({
                "turn_number": memory["turn_number"],
                "text": memory["text"],
                "score": score
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:k]

    def history_for_prompt(self):
        """
        Return the most recent conversation turns that fit
        within MAX_CONTEXT_TOKENS.

        Older turns remain stored in the original buffer.
        """

        selected_turns = []
        token_count = 0

        # Reset this flag for the current prompt calculation.
        self.older_turns_dropped = False

        for turn in reversed(self.buffer):
            formatted = f"{turn['role']}: {turn['text']}"
            turn_tokens = len(formatted.split())

            if token_count + turn_tokens > MAX_CONTEXT_TOKENS:
                self.older_turns_dropped = True
                break

            selected_turns.append(formatted)
            token_count += turn_tokens

        selected_turns.reverse()

        self.last_buffer_tokens = token_count

        return selected_turns

    def get_buffer_size(self):
        """Return the number of stored conversation turns."""

        return len(self.buffer)

    def get_buffer_token_count(self):
        """Return the approximate token count of prompt history."""

        self.history_for_prompt()
        return self.last_buffer_tokens
