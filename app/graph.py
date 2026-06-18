from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import START, MessagesState, StateGraph

from .config import settings

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful, friendly assistant. "
        "Always reply in the same language the user writes in. "
        "Be concise and clear."
    )
)


def build_model() -> ChatOllama:
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
        # Best-effort disable of qwen3 "thinking"; any leaked <think> blocks
        # are stripped in chat.extract_answer as a safety net.
        reasoning=False,
        # Don't hard-fail startup if the model probe is flaky; /health checks it.
        validate_model_on_init=False,
    )


def build_graph(checkpointer):
    """A minimal single-node chat graph.

    Multi-turn memory is NOT kept in this function: the checkpointer reloads
    the prior messages for a given thread_id, MessagesState's reducer appends
    the new turn, and the model sees the full history every call.
    """
    model = build_model()

    async def chat_node(state: MessagesState):
        response = await model.ainvoke([SYSTEM_PROMPT, *state["messages"]])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    return builder.compile(checkpointer=checkpointer)
