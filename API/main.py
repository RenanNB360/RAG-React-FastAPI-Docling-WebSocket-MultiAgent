from fastapi import FastAPI
from router import websocket_rag

app = FastAPI(
    title="Multi-Agent RAG System API",
    description="API for a Multi-Agent Retrieval-Augmented Generation system using WebSockets.",
    version="1.0.0",
)

app.include_router(websocket_rag.router, prefix="/ws", tags=["WebSocket RAG"])


@app.get("/health", summary="Health Check")
async def health_check():
    from router.websocket_rag import _retriever, _agent_workflow
    rag_status = "initialized" if _retriever and _agent_workflow else "failed to initialize"
    return {"status": "ok", "message": "API is running", "rag_system_status": rag_status}