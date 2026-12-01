
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient

from app.config import (
    FOUNDRY_PROJECT_ENDPOINT,
    FOUNDRY_AGENT_NAME,
)

credential = DefaultAzureCredential()

project = AIProjectClient(
    endpoint=FOUNDRY_PROJECT_ENDPOINT,
    credential=credential,
)

try:

    # Create OpenAI client bound to the agent
    openai = project.get_openai_client(
        agent_name=FOUNDRY_AGENT_NAME
    )

    # Create a conversation
    conversation = openai.conversations.create()

    print("Conversation ID:", conversation.id)

    # Send a test question
    response = openai.responses.create(
        conversation=conversation.id,
        input="Explain what an enterprise RAG application is."
    )

    print("\nAgent Response:\n")
    print(response.output_text)

    print("\nAgent connectivity test successful.")

finally:
    project.close()
    credential.close()
