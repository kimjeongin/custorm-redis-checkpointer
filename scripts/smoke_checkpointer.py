"""Directly verify that the custom Valkey checkpointer persists checkpoints.

Run (with `docker compose up -d` and Ollama already running):

    uv run python -m scripts.smoke_checkpointer

It sends two turns on one thread (the 2nd depends on remembering the 1st),
then prints the checkpoint count, the stored message count, the raw Valkey
keys, and the TTL on each — so you can see the saver actually wrote data AND
that the sliding expiry is set. All inspection goes through the same GLIDE
client the saver uses.
"""

import asyncio

from glide import InfoSection
from langchain_core.messages import HumanMessage

from app.chat import extract_answer
from app.checkpointer import make_checkpointer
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

        # --- inspect Valkey through the saver's GLIDE client (still open) ---
        client = checkpointer.client
        info = (await client.info([InfoSection.SERVER])).decode()
        fields = dict(
            line.split(":", 1) for line in info.splitlines() if ":" in line
        )
        server = f"{fields.get('server_name', '?')} {fields.get('valkey_version', '?')}"

        keys, cursor = [], b"0"
        while True:
            cursor, batch = await client.scan(cursor, match="checkpoint*", count=500)
            keys += [k.decode() for k in batch]
            if cursor == b"0":
                break
        keys.sort()
        ttls = {k: await client.ttl(k) for k in keys[:10]}

    print("\n--- verification ---")
    print(f"thread_id            : {THREAD_ID}")
    print(f"checkpoints in thread: {checkpoint_count}")
    print(f"messages persisted   : {stored}")
    print(f"server (INFO)        : {server}")
    print(f"valkey keys 'checkpoint*': {len(keys)}")
    for key in keys[:10]:
        print(f"    {key}  (ttl={ttls[key]}s)")
    if len(keys) > 10:
        print(f"    … (+{len(keys) - 10} more)")


if __name__ == "__main__":
    asyncio.run(main())
