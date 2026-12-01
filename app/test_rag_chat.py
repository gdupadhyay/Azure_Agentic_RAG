from app.orchestrator import rag_chat

from app.config import (
    DEV_TENANT_ID,
    DEV_USER_ID,
)


def main():
    print("\n========== ENTERPRISE RAG CHAT ==========")

    conversation_id = None

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ("exit", "quit"):
            print("Chat session ended.")
            break

        if not question:
            continue

        try:
            result = rag_chat(
                question=question,
                tenant_id=DEV_TENANT_ID,
                user_id=DEV_USER_ID,
                conversation_id=conversation_id,
            )

            conversation_id = result["conversation_id"]

            print("\nAssistant:")
            print(result["answer"])

            print("\nSources:")

            if result["sources"]:
                for source in result["sources"]:
                    print(
                        f"- {source['document_name']} "
                        f"(Page {source['page_number']})"
                    )
            else:
                print("No supporting documents found.")

            print("\nConversation ID:")
            print(conversation_id)

        except Exception as exc:
            print("\nChat request failed:")
            print(str(exc))

if __name__ == "__main__":
    main()