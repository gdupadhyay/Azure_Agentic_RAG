
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import OpenAI

from app.config import (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_EMBEDDING_DEPLOYMENT,)

credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://ai.azure.com/.default",
)

client = OpenAI(
    base_url=(
        AZURE_OPENAI_ENDPOINT.rstrip("/") + "/openai/v1/"
    ),
    api_key=token_provider,
)

try:
    response = client.embeddings.create(
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        input="This is a test document for enterprise RAG.",
    )

    vector = response.data[0].embedding

    print("Embedding deployment:", AZURE_OPENAI_EMBEDDING_DEPLOYMENT)
    print("Vector dimensions:", len(vector))

    if len(vector) != 1536:
        raise ValueError(
            f"Expected 1536 dimensions, received {len(vector)}"
        )

    print("Embedding test successful.")

finally:
    client.close()
    credential.close()
