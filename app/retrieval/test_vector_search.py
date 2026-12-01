import logging

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import OpenAI

from app.config import (
    AZURE_SEARCH_ENDPOINT,
    AZURE_SEARCH_INDEX_NAME,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    DEV_TENANT_ID,
    DEV_USER_ID,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_vector_search():
    if not DEV_TENANT_ID or not DEV_USER_ID:
        raise ValueError(
            "Set DEV_TENANT_ID and DEV_USER_ID in .env"
        )

    question = input(
        "\nEnter a question about your uploaded PDFs: "
    ).strip()

    if not question:
        raise ValueError("Question cannot be empty")

    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://ai.azure.com/.default",
    )

    openai_client = OpenAI(
        base_url=(
            AZURE_OPENAI_ENDPOINT.rstrip("/")
            + "/openai/v1/"
        ),
        api_key=token_provider,
    )

    search_client = SearchClient(
        endpoint=AZURE_SEARCH_ENDPOINT,
        index_name=AZURE_SEARCH_INDEX_NAME,
        credential=credential,
    )

    try:
        # Step 1: Convert the question into an embedding.
        embedding_response = (
            openai_client.embeddings.create(
                model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                input=question,
            )
        )

        query_vector = (
            embedding_response.data[0].embedding
        )

        if len(query_vector) != 1536:
            raise ValueError(
                f"Expected 1536 dimensions, got "
                f"{len(query_vector)}"
            )

        # Step 2: Create the vector query.
        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=5,
            fields="contentVector",
        )

        # Step 3: Apply tenant and user isolation.
        tenant_id = DEV_TENANT_ID.replace("'", "''")
        user_id = DEV_USER_ID.replace("'", "''")

        security_filter = (
            f"tenantId eq '{tenant_id}' "
            f"and ownerUserId eq '{user_id}'"
        )

        # Step 4: Search Azure AI Search.
        results = search_client.search(
            vector_queries=[vector_query],
            filter=security_filter,
            vector_filter_mode="preFilter",
            select=[
                "id",
                "content",
                "documentId",
                "documentName",
                "pageNumber",
            ],
            top=5,
        )

        print("\n========== SEARCH RESULTS ==========")

        result_count = 0

        for result in results:
            result_count += 1

            print(f"\nResult #{result_count}")
            print(f"Document : {result['documentName']}")
            print(f"Page     : {result['pageNumber']}")
            print(f"Score    : {result['@search.score']}")
            print("\nContent:")
            print(result["content"])
            print("-" * 70)

        if result_count == 0:
            print(
                "\nNo matching documents found for "
                "the current tenant/user filter."
            )

        else:
            print(
                f"\nSuccessfully retrieved "
                f"{result_count} document chunks."
            )

        print("\nVector search test completed.")

    except Exception:
        logger.exception("Vector search test failed")
        raise

    finally:
        search_client.close()
        openai_client.close()
        credential.close()

if __name__ == "__main__":
    test_vector_search()