
import hashlib
import logging
import uuid

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from azure.core.exceptions import ResourceExistsError
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from azure.storage.blob import BlobServiceClient, ContentSettings
from openai import OpenAI
from pypdf import PdfReader

from app.config import (
    AZURE_STORAGE_ACCOUNT_NAME,
    AZURE_STORAGE_CONTAINER,
    AZURE_SEARCH_ENDPOINT,
    AZURE_SEARCH_INDEX_NAME,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    DEV_TENANT_ID,
    DEV_USER_ID,
    PDF_CHUNK_SIZE,
    PDF_CHUNK_OVERLAP,
    PDF_MAX_FILE_SIZE_MB,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EMBEDDING_BATCH_SIZE = 32
SEARCH_UPLOAD_BATCH_SIZE = 100


def validate_pdf(file_path: Path) -> bytes:
    """Validate the PDF file and return its bytes."""

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {file_path.name}")

    max_bytes = PDF_MAX_FILE_SIZE_MB * 1024 * 1024
    file_bytes = file_path.read_bytes()

    if len(file_bytes) > max_bytes:
        raise ValueError(
            f"{file_path.name} exceeds the "
            f"{PDF_MAX_FILE_SIZE_MB} MB limit"
        )

    if not file_bytes.startswith(b"%PDF-"):
        raise ValueError(
            f"{file_path.name} is not a valid PDF file"
        )

    return file_bytes


def extract_pdf_pages(pdf_bytes: bytes) -> list:
    """Extract text from each PDF page, preserving page numbers."""

    reader = PdfReader(BytesIO(pdf_bytes))

    if reader.is_encrypted:
        raise ValueError(
            "Encrypted PDFs are not supported: "
            "please provide an unencrypted PDF."
        )

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())

        if text:
            pages.append({
                "page_number": page_number,
                "text": text,
            })

    if not pages:
        raise ValueError(
            "No extractable text found. "
            "This may be a scanned PDF requiring OCR."
        )

    return pages


def chunk_text(text: str) -> list:
    """Split text into overlapping character-based chunks."""

    if PDF_CHUNK_SIZE <= 0:
        raise ValueError("PDF_CHUNK_SIZE must be positive")

    if not 0 <= PDF_CHUNK_OVERLAP < PDF_CHUNK_SIZE:
        raise ValueError(
            "PDF_CHUNK_OVERLAP must be smaller than "
            "PDF_CHUNK_SIZE"
        )

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + PDF_CHUNK_SIZE, text_length)

        # Prefer breaking at a word boundary.
        if end < text_length:
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(end - PDF_CHUNK_OVERLAP, start + 1)

    return chunks


def generate_embeddings(
    openai_client: OpenAI,
    texts: list,
) -> list:
    """Generate embeddings in batches."""

    all_embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[
            start:start + EMBEDDING_BATCH_SIZE
        ]

        response = openai_client.embeddings.create(
            model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            input=batch,
        )

        ordered = sorted(
            response.data,
            key=lambda item: item.index,
        )

        all_embeddings.extend(
            item.embedding for item in ordered
        )

    return all_embeddings


def upload_search_records(
    search_client: SearchClient,
    records: list,
) -> int:
    """Upload search documents in batches and check failures."""

    uploaded = 0

    for start in range(0, len(records), SEARCH_UPLOAD_BATCH_SIZE):
        batch = records[
            start:start + SEARCH_UPLOAD_BATCH_SIZE
        ]

        results = search_client.upload_documents(
            documents=batch
        )

        failures = [
            result for result in results
            if not result.succeeded
        ]

        if failures:
            details = [
                {
                    "key": result.key,
                    "error": result.error_message,
                }
                for result in failures
            ]

            raise RuntimeError(
                f"Azure AI Search upload failures: {details}"
            )

        uploaded += len(results)

    return uploaded


def ingest_pdf(
    file_path: Path,
    tenant_id: str,
    user_id: str,
    credential,
    blob_service: BlobServiceClient,
    search_client: SearchClient,
    openai_client: OpenAI,
) -> dict:
    """Ingest one PDF into Blob Storage and Azure AI Search."""

    if not tenant_id or not user_id:
        raise ValueError(
            "tenant_id and user_id are required"
        )

    file_bytes = validate_pdf(file_path)
    pages = extract_pdf_pages(file_bytes)

    document_id = str(uuid.uuid4())
    uploaded_at = datetime.now(timezone.utc)

    safe_filename = Path(file_path.name).name

    blob_name = (
        f"{tenant_id}/{user_id}/"
        f"{document_id}/{safe_filename}"
    )

    container_client = blob_service.get_container_client(
        AZURE_STORAGE_CONTAINER
    )

    try:
        container_client.create_container()
    except ResourceExistsError:
        pass

    blob_client = container_client.get_blob_client(
        blob_name
    )

    blob_client.upload_blob(
        file_bytes,
        overwrite=True,
        content_settings=ContentSettings(
            content_type="application/pdf"
        ),
    )

    blob_url = blob_client.url

    # Build chunks and preserve source page numbers.
    chunk_records = []

    for page in pages:
        page_chunks = chunk_text(page["text"])

        for chunk_number, chunk in enumerate(
            page_chunks,
            start=1,
        ):
            chunk_id = hashlib.sha256(
                (
                    f"{document_id}:"
                    f"{page['page_number']}:"
                    f"{chunk_number}"
                ).encode("utf-8")
            ).hexdigest()

            chunk_records.append({
                "id": chunk_id,
                "content": chunk,
                "documentId": document_id,
                "documentName": safe_filename,
                "pageNumber": page["page_number"],
                "tenantId": tenant_id,
                "ownerUserId": user_id,
                "blobUrl": blob_url,
                "uploadedAt": uploaded_at,
            })

    texts = [
        record["content"]
        for record in chunk_records
    ]

    embeddings = generate_embeddings(
        openai_client,
        texts,
    )

    for record, embedding in zip(
        chunk_records,
        embeddings,
    ):
        if len(embedding) != 1536:
            raise ValueError(
                "Unexpected embedding dimensions: "
                f"{len(embedding)}"
            )

        record["contentVector"] = embedding

    uploaded_count = upload_search_records(
        search_client,
        chunk_records,
    )

    return {
        "document_id": document_id,
        "document_name": safe_filename,
        "pages_extracted": len(pages),
        "chunks_created": len(chunk_records),
        "chunks_indexed": uploaded_count,
        "blob_name": blob_name,
    }


def ingest_directory(directory: Path):
    """Ingest all PDF files in a directory."""

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    if not DEV_TENANT_ID or not DEV_USER_ID:
        raise ValueError(
            "Set DEV_TENANT_ID and DEV_USER_ID in .env"
        )

    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://ai.azure.com/.default",
    )

    storage_account_url = (
        "https://"
        f"{AZURE_STORAGE_ACCOUNT_NAME}"
        ".blob.core.windows.net"
    )

    blob_service = BlobServiceClient(
        account_url=storage_account_url,
        credential=credential,
    )

    search_client = SearchClient(
        endpoint=AZURE_SEARCH_ENDPOINT,
        index_name=AZURE_SEARCH_INDEX_NAME,
        credential=credential,
    )

    openai_client = OpenAI(
        base_url=(
            AZURE_OPENAI_ENDPOINT.rstrip("/")
            + "/openai/v1/"
        ),
        api_key=token_provider,
    )

    pdf_files = sorted(
        path for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        logger.warning("No PDF files found in %s", directory)
        return

    successful = 0
    failed = 0

    try:
        for pdf_file in pdf_files:
            logger.info("Processing PDF: %s", pdf_file.name)

            try:
                result = ingest_pdf(
                    file_path=pdf_file,
                    tenant_id=DEV_TENANT_ID,
                    user_id=DEV_USER_ID,
                    credential=credential,
                    blob_service=blob_service,
                    search_client=search_client,
                    openai_client=openai_client,
                )

                successful += 1

                print("\nPDF ingestion successful:")
                for key, value in result.items():
                    print(f"{key}: {value}")

            except Exception:
                failed += 1
                logger.exception(
                    "Failed to ingest %s",
                    pdf_file.name,
                )

        print("\n========== INGESTION SUMMARY ==========")
        print(f"PDF files found : {len(pdf_files)}")
        print(f"Successful     : {successful}")
        print(f"Failed         : {failed}")
        print("=======================================")

    finally:
        openai_client.close()
        search_client.close()
        blob_service.close()
        credential.close()


if __name__ == "__main__":
    ingest_directory(
        Path("C:\\Ganesh\\Agentic_AI\\Azure_Certification\\AI_103\\Luke_Ginn\\2_Agentic_RAG\\Data\\invoices")
    )
