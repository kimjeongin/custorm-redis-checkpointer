"""Service layer wrapping the compiled LangGraph graph.

The graph + checkpointer are created during FastAPI's lifespan and stored on
``runtime``. Both the REST API and the Gradio UI call the helpers here.
"""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage

# A complete <think>...</think> block.
_THINK_COMPLETE = re.compile(r"<think>.*?</think>", re.DOTALL)
# An unclosed <think>... block running to the end (seen mid-stream).
_THINK_OPEN = re.compile(r"<think>.*$", re.DOTALL)


class _Runtime:
    """Holds the compiled graph + checkpointer for the app's lifetime."""

    graph = None
    checkpointer = None


runtime = _Runtime()


def extract_answer(text: str) -> str:
    """Strip qwen3 reasoning (`<think>` blocks) so only the answer is shown."""
    text = _THINK_COMPLETE.sub("", text or "")
    text = _THINK_OPEN.sub("", text)
    return text.lstrip("\n").lstrip()


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


async def ainvoke_reply(thread_id: str, message: str) -> str:
    """Non-streaming: run one turn, return the cleaned reply."""
    result = await runtime.graph.ainvoke(
        {"messages": [HumanMessage(content=message)]}, _config(thread_id)
    )
    return extract_answer(result["messages"][-1].content).strip()


async def astream_raw(thread_id: str, message: str):
    """Yield the growing *raw* assistant text, token by token."""
    raw = ""
    async for chunk, _meta in runtime.graph.astream(
        {"messages": [HumanMessage(content=message)]},
        _config(thread_id),
        stream_mode="messages",
    ):
        text = getattr(chunk, "content", "") or ""
        if text:
            raw += text
            yield raw


async def astream_answer(thread_id: str, message: str):
    """Yield the growing *answer* for the UI (thinking hidden behind a hint)."""
    saw_token = False
    async for raw in astream_raw(thread_id, message):
        saw_token = True
        answer = extract_answer(raw)
        if not answer and "<think>" in raw and "</think>" not in raw:
            yield "_🤔 생각 중…_"
        else:
            yield answer or "_🤔 생각 중…_"
    if not saw_token:
        yield "(빈 응답)"


async def aget_history(thread_id: str) -> list[tuple[str, str]]:
    """Read the persisted conversation for a thread straight from the checkpoint."""
    state = await runtime.graph.aget_state(_config(thread_id))
    messages = (state.values or {}).get("messages", []) if state else []
    role_map = {"human": "user", "ai": "assistant"}
    out: list[tuple[str, str]] = []
    for m in messages:
        role = role_map.get(getattr(m, "type", ""), getattr(m, "type", "unknown"))
        content = m.content
        if role == "assistant":
            content = extract_answer(content).strip()
        out.append((role, content))
    return out
