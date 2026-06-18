import json

import httpx
import redis.asyncio as aredis
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from . import chat
from .config import settings
from .schemas import ChatRequest, ChatResponse, HistoryMessage, HistoryResponse

router = APIRouter(tags=["chat"])


def _require_graph():
    if chat.runtime.graph is None:
        raise HTTPException(status_code=503, detail="Graph not ready yet")


@router.get("/health")
async def health():
    """Liveness + dependency check (Valkey & Ollama)."""
    status: dict = {"app": "ok", "model": settings.ollama_model}

    try:
        client = aredis.from_url(settings.valkey_url)
        await client.ping()
        await client.aclose()
        status["valkey"] = "connected"
    except Exception as exc:  # noqa: BLE001
        status["valkey"] = f"error: {exc}"

    try:
        async with httpx.AsyncClient(timeout=3.0) as http:
            resp = await http.get(f"{settings.ollama_base_url}/api/tags")
            tags = [m.get("name", "") for m in resp.json().get("models", [])]
        status["ollama"] = "connected"
        status["model_available"] = settings.ollama_model in tags
    except Exception as exc:  # noqa: BLE001
        status["ollama"] = f"error: {exc}"

    return status


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """Single-turn request; multi-turn memory comes from the checkpointer."""
    _require_graph()
    reply = await chat.ainvoke_reply(req.thread_id, req.message)
    return ChatResponse(thread_id=req.thread_id, reply=reply)


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Token streaming over Server-Sent Events."""
    _require_graph()

    async def event_gen():
        emitted = ""
        async for raw in chat.astream_raw(req.thread_id, req.message):
            answer = chat.extract_answer(raw)
            delta = answer[len(emitted):] if answer.startswith(emitted) else answer
            emitted = answer
            if delta:
                payload = {"type": "token", "content": delta}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        end = {"type": "end", "content": emitted}
        yield f"data: {json.dumps(end, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.get("/threads/{thread_id}/history", response_model=HistoryResponse)
async def thread_history(thread_id: str):
    """Read a thread's persisted messages straight out of the checkpoint."""
    _require_graph()
    messages = await chat.aget_history(thread_id)
    return HistoryResponse(
        thread_id=thread_id,
        messages=[HistoryMessage(role=r, content=c) for r, c in messages],
    )


@router.delete("/threads/{thread_id}")
async def delete_thread(thread_id: str):
    """Delete all checkpoints for a thread."""
    cp = chat.runtime.checkpointer
    if cp is None:
        raise HTTPException(status_code=503, detail="Checkpointer not ready")
    await cp.adelete_thread(thread_id)
    return {"deleted": thread_id}
