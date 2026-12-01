from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

router = APIRouter()

class ChatRequest(BaseModel):
    session_id: str
    question: str

@router.post("/chat")
async def chat(
    request: ChatRequest,
    current_user = Depends(get_current_user),
):

    try:

        session = await session_manager.get_session(
            session_id=request.session_id,
            user_id=current_user.user_id,
            tenant_id=current_user.tenant_id,
        )

        result = await run_agent(
            conversation_id=session["conversation_id"],
            agent_name=session["agent_id"],
            question=request.question,
        )

        await save_message(
            session_id=request.session_id,
            user_id=current_user.user_id,
            question=request.question,
            answer=result["answer"],
        )

        return {
            "session_id": request.session_id,
            "answer": result["answer"],
            "response_id": result["response_id"],
        }

    except PermissionError:
        raise HTTPException(
            status_code=403,
            detail="Session access denied",
        )