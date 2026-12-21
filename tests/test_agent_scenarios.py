
from src.agent import run_agent


scenarios = [
    ("Scenario 1", "ORD000266 was delivered so late, what do I get?"),
    ("Scenario 2", "Order ORD000047 arrived late"),
    ("Scenario 3", "ORD000009 reached after a long wait"),
    ("Scenario 4", "ORD000001 was a bit late"),
    ("Scenario 5", "ORD000002 was fine, just checking the status"),
    ("Scenario 6", "ORD999999 never reached me"),
    ("Scenario 7", "Where is ORD00026?"),
    ("Scenario 8", "How long does a card refund take?"),
]

for name, message in scenarios:
    print("\n" + "=" * 75)
    print(name)
    print("Message:", message)

    # A new session ensures each scenario is independent.
    session = {}
    result = run_agent(message, session)

    print("\nANSWER:")
    print(result["answer"])

    print("\nTOOLS CALLED:")
    print([item["action"] for item in result["trace"]])

    print("\nTRACE:")
    for item in result["trace"]:
        print(item)
