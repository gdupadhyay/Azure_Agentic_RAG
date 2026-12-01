import logging
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition

from app.config import (FOUNDRY_PROJECT_ENDPOINT, FOUNDRY_AGENT_NAME, FOUNDRY_CHAT_MODEL,)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


AGENT_INSTRUCTIONS = """
You are an Enterprise Document Intelligence Assistant.

Your primary responsibility is to answer questions
based on enterprise documents provided to you.

Operating instructions:

1. Understand the user's question carefully.
2. Use retrieved document content as the primary source of information when answering RAG questions.
3. Provide accurate and concise answers.
4. Never fabricate document contents, facts, statistics, or references.
5. When document evidence is available, identify the document name and page number.
6. If the available information is insufficient, clearly inform the user.
7. Distinguish between information found in documents and general knowledge.
8. Follow application-provided access restrictions.
9. Do not claim to have searched documents unless retrieval evidence was actually provided.
10. Structure answers using headings and bullet points when appropriate.

"""

def create_agent():
    credential = DefaultAzureCredential()
    project = AIProjectClient( endpoint=FOUNDRY_PROJECT_ENDPOINT, credential=credential, )

    try:

        logger.info("Creating Microsoft Foundry agent...")
        agent = project.agents.create_version(
            agent_name=FOUNDRY_AGENT_NAME,
            definition=PromptAgentDefinition(
                model=FOUNDRY_CHAT_MODEL,
                instructions=AGENT_INSTRUCTIONS,
            ),
        )

        logger.info("Agent created successfully")

        print("\n========== AGENT DETAILS ==========")
        print(f"Agent ID      : {agent.id}")
        print(f"Agent Name    : {agent.name}")
        print(f"Agent Version : {agent.version}")
        print(f"Model         : {FOUNDRY_CHAT_MODEL}")
        print("==================================\n")
        return agent

    except Exception:
        logger.exception("Agent creation failed")
        raise

    finally:
        project.close()
        credential.close()


if __name__ == "__main__":
    create_agent()