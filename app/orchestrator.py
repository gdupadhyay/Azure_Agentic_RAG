from app.agents.foundry_agent import (
    openai_client,
)

async def run_agent(
    conversation_id: str,
    agent_name: str,
    question: str,
):

    response = openai_client.responses.create(
        conversation=conversation_id,
        input=question,
        extra_body={
            "agent_reference": {
                "name": agent_name,
                "type": "agent_reference",
            }
        },
    )

    return {
        "answer": response.output_text,
        "response_id": response.id,
    }