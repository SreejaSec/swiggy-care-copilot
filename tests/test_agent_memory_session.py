
from src.agent import run_agent

messages = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

session = {}

for turn_number, message in enumerate(messages, start=1):
    result = run_agent(message, session)
    memory = session["_memory"]

    tools_called = [item["action"] for item in result["trace"]]

    print(f"\nTURN {turn_number}")
    print("USER:", message)
    print("ANSWER:", result["answer"])
    print("TOOLS:", tools_called)
    print("BUFFER TOKENS:", memory.get_buffer_token_count())
    print("OLDER TURNS DROPPED:", memory.older_turns_dropped)

print("\nKEY FACTS:")
print(memory.key_facts)

print("\nTURN 12 VECTOR RECALL:")
for item in memory.recall(messages[11], k=3):
    if item["turn_number"] != 12:
        print(
            f"Turn {item['turn_number']}: {item['text']} "
            f"(similarity: {item['score']:.4f})"
        )
