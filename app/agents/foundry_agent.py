from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential

from app.config import FOUNDRY_PROJECT_ENDPOINT

credential = DefaultAzureCredential()

project_client = AIProjectClient(
    endpoint=FOUNDRY_PROJECT_ENDPOINT,
    credential=credential,
)

openai_client = project_client.get_openai_client()