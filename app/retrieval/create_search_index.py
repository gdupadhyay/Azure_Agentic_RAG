import logging
from azure.identity import DefaultAzureCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    VectorSearch,
    VectorSearchProfile,
    HnswAlgorithmConfiguration,
)

from app.config import (AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_INDEX_NAME,)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EMBEDDING_DIMENSIONS = 1536

def create_search_index():
    
    credential = DefaultAzureCredential()
    index_client = SearchIndexClient(endpoint=AZURE_SEARCH_ENDPOINT, credential=credential,)

    fields = [
        # Unique identifier for each document chunk
        SimpleField(
            name="id",
            type=SearchFieldDataType.String,
            key=True,
        ),

        # Extracted PDF text
        SearchableField(
            name="content",
            type=SearchFieldDataType.String,
        ),

        # Vector generated from the chunk
        SearchField(
            name="contentVector",
            type=SearchFieldDataType.Collection(
                SearchFieldDataType.Single
            ),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="vector-profile",
        ),

        # Document metadata
        SimpleField(
            name="documentId",
            type=SearchFieldDataType.String,
            filterable=True,
        ),
        SimpleField(
            name="documentName",
            type=SearchFieldDataType.String,
            filterable=True,
        ),
        SimpleField(
            name="pageNumber",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
        ),

        # Multi-user security metadata
        SimpleField(
            name="tenantId",
            type=SearchFieldDataType.String,
            filterable=True,
        ),
        SimpleField(
            name="ownerUserId",
            type=SearchFieldDataType.String,
            filterable=True,
        ),

        # Original PDF location in Blob Storage
        SimpleField(
            name="blobUrl",
            type=SearchFieldDataType.String,
        ),

        # Ingestion timestamp
        SimpleField(
            name="uploadedAt",
            type=SearchFieldDataType.DateTimeOffset,
            filterable=True,
            sortable=True,
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name="hnsw-config",
                kind="hnsw",
                parameters={
                    "m": 4,
                    "efConstruction": 400,
                    "efSearch": 500,
                    "metric": "cosine",
                },
            )
        ],
        profiles=[
            VectorSearchProfile(
                name="vector-profile",
                algorithm_configuration_name="hnsw-config",
            )
        ],
    )

    index = SearchIndex(
        name=AZURE_SEARCH_INDEX_NAME,
        fields=fields,
        vector_search=vector_search,
    )

    try:
        logger.info(
            "Creating or updating index: %s",
            AZURE_SEARCH_INDEX_NAME,
        )

        result = index_client.create_or_update_index(index)

        logger.info(
            "Search index ready: %s",
            result.name,
        )

        print("\nSearch index created successfully.")
        print(f"Index name: {result.name}")
        print(f"Embedding dimensions: {EMBEDDING_DIMENSIONS}")

    except Exception:
        logger.exception("Failed to create search index")
        raise

    finally:
        index_client.close()
        credential.close()


if __name__ == "__main__":
    create_search_index()
