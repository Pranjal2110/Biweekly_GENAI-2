"""Interactive CLI for the University Academic & Hostel Policy Advisor."""

from rag import answer, get_vector_store


def main() -> None:
    print("========================================")
    print(" UNIVERSITY ACADEMIC & HOSTEL")
    print(" POLICY ADVISOR")
    print("========================================\n")

    print("Loading knowledge base...")
    try:
        get_vector_store()
        print("ChromaDB ready!\n")
    except Exception as exc:
        print(f"Error initializing knowledge base: {exc}")
        return

    print("Ask any question about university policies.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            result = answer(user_input)
            sources_str = ", ".join(result["sources"]) if result["sources"] else "None"
            print(f"\nAnswer: {result['answer']}")
            print(f"Sources: [{sources_str}]\n")
        except Exception as exc:
            print(f"\nOperational Error: {exc}\n")


if __name__ == "__main__":
    main()
