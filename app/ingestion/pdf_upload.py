from uuid import uuid4
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

router = APIRouter()

credential = DefaultAzureCredential()

blob_service = BlobServiceClient(
    account_url="https://myragstorage001.blob.core.windows.net",
    credential=credential,
)

container = blob_service.get_container_client(
    "uploaded-documents"
)

@router.post("/documents/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
):
    uploaded = []

    for file in files:

        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported",
            )

        document_id = str(uuid4())

        blob_name = f"{document_id}/{Path(file.filename).name}"

        blob_client = container.get_blob_client(blob_name)

        content = await file.read()

        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF document",
            )

        blob_client.upload_blob(
            content,
            overwrite=False,
        )

        uploaded.append({
            "document_id": document_id,
            "filename": file.filename,
            "blob_name": blob_name,
            "status": "uploaded",
        })

    return {
        "message": "Documents uploaded successfully",
        "documents": uploaded,
    }