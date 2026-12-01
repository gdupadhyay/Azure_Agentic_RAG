from uuid import uuid4

class SessionManager:

    def __init__(self, db):
        self.db = db

    async def create_session(
        self,
        user_id: str,
        tenant_id: str,
        conversation_id: str,
        agent_id: str,
    ):

        session_id = str(uuid4())

        session = {
            "session_id": session_id,
            "user_id": user_id,
            "tenant_id": tenant_id,
            "conversation_id": conversation_id,
            "agent_id": agent_id,
        }

        await self.db.sessions.insert(session)

        return session

    async def get_session(
        self,
        session_id: str,
        user_id: str,
        tenant_id: str,
    ):

        session = await self.db.sessions.find_one({
            "session_id": session_id,
            "user_id": user_id,
            "tenant_id": tenant_id,
        })

        if not session:
            raise PermissionError(
                "Session not found or access denied"
            )

        return session