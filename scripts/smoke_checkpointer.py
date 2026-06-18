"""Directly verify that the custom Valkey checkpointer persists checkpoints.

Run (with `docker compose up -d` and Ollama already running):

    uv run python -m scripts.smoke_checkpointer

It sends two turns on one thread (the 2nd depends on remembering the 1st),
then prints the checkpoint count, the stored message count, the raw Valkey
keys, and the TTL on a checkpoint key — so you can see the saver actually
wrote data AND that the sliding expiry is set.
"""

import asyncio

import redis.asyncio as aredis
from langchain_core.messages import HumanMessage

from app.chat import extract_answer
from app.checkpointer import make_checkpointer
from app.config import settings
from app.graph import build_graph

THREAD_ID = "smoke-thread"
TURNS = [
    "내 이름은 정인이야. 기억해줘.",
    "방금 내가 말한 내 이름이 뭐였지?",
]


async def main():
    config = {"configurable": {"thread_id": THREAD_ID}}

    async with make_checkpointer() as checkpointer:
        graph = build_graph(checkpointer)

        for turn in TURNS:
            result = await graph.ainvoke({"messages": [HumanMessage(content=turn)]}, config)
            reply = extract_answer(result["messages"][-1].content).strip()
            print(f"\nUSER: {turn}\nBOT : {reply}")

        checkpoint_count = 0
        async for _ in checkpointer.alist(config):
            checkpoint_count += 1

        state = await graph.aget_state(config)
        stored = len((state.values or {}).get("messages", []))

    print("\n--- verification ---")
    print(f"thread_id            : {THREAD_ID}")
    print(f"checkpoints in thread: {checkpoint_count}")
    print(f"messages persisted   : {stored}")

    client = aredis.from_url(settings.valkey_url)
    info = await client.info("server")
    # Valkey advertises redis_version=7.2.4 for client compat; the real engine
    # version lives in valkey_version.
    server = f"{info.get('server_name', '?')} {info.get('valkey_version') or info.get('redis_version', '?')}"
    keys = sorted(k.decode() if isinstance(k, bytes) else k for k in await client.keys("checkpoint*"))
    print(f"server (INFO)        : {server}")
    print(f"valkey keys 'checkpoint*': {len(keys)}")
    for key in keys[:10]:
        ttl = await client.ttl(key)
        print(f"    {key}  (ttl={ttl}s)")
    if len(keys) > 10:
        print(f"    … (+{len(keys) - 10} more)")
    await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
