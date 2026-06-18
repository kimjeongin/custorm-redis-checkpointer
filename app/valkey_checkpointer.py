"""A hand-written LangGraph checkpointer for Valkey (or any RESP server).

Why this exists
---------------
The official ``langgraph-checkpoint-redis`` saver stores checkpoints as
RedisJSON documents and *queries* them through RediSearch indices. Those are
Redis Inc. modules — bundled into Redis 8, but **absent from Valkey** (and only
partially emulated by ``valkey-search``, which is vector-only today). Redis 8's
licensing (AGPLv3 / RSALv2 / SSPLv1) is also why we left it.

So this saver speaks **only core commands** (``HSET`` / ``ZADD`` / ``SADD`` /
``SCAN`` / ``EXPIRE``) and needs **no modules and no index setup** — it runs on
Valkey, older Redis, or any RESP-compatible server. The observable behaviour is
identical to the built-in savers (it passes the same get/put/list/delete
contract); only the storage layout differs. As a bonus it sets a **native,
sliding TTL** on every write, so idle threads evaporate on their own — no cron.

Storage layout (all keys human-readable in RedisInsight)
--------------------------------------------------------
- ``{prefix}:cp:{thread}:{ns}:{checkpoint_id}``     HASH  {cp, metadata, parent}
- ``{prefix}:writes:{thread}:{ns}:{checkpoint_id}`` HASH  {f"{task_id}:{idx}": write}
- ``{prefix}:index:{thread}:{ns}``                  ZSET  member=checkpoint_id (ordering)
- ``{prefix}:threads``                              SET   "thread\\x00ns" tokens (cross-thread list)

Checkpoint ids are time-sortable (uuid6), so the per-thread sorted set replaces
RediSearch for "latest" and "list" — exactly how the SQLite/Postgres savers
rely on ``ORDER BY checkpoint_id``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    get_checkpoint_metadata,
)
from redis.asyncio import Redis

_SEP = b"\x00"  # NUL: never appears in serializer type tags or channel names


class AsyncValkeySaver(BaseCheckpointSaver):
    """Async LangGraph checkpointer backed by core Valkey/Redis commands.

    Args:
        client: A connected ``redis.asyncio.Redis`` (``decode_responses=False``).
        ttl_seconds: Sliding expiry refreshed on every write. ``None``/``0``
            disables expiry (checkpoints persist forever).
        key_prefix: Namespace for all keys this saver creates.
        serde: Optional serializer; defaults to LangGraph's JsonPlusSerializer.
    """

    def __init__(
        self,
        client: Redis,
        *,
        ttl_seconds: int | None = None,
        key_prefix: str = "checkpoint",
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self.client = client
        self.ttl_seconds = ttl_seconds or None
        self.key_prefix = key_prefix

    # ----------------------------------------------------------------- keys
    def _cp_key(self, thread_id: str, ns: str, checkpoint_id: str) -> str:
        return f"{self.key_prefix}:cp:{thread_id}:{ns}:{checkpoint_id}"

    def _writes_key(self, thread_id: str, ns: str, checkpoint_id: str) -> str:
        return f"{self.key_prefix}:writes:{thread_id}:{ns}:{checkpoint_id}"

    def _index_key(self, thread_id: str, ns: str) -> str:
        return f"{self.key_prefix}:index:{thread_id}:{ns}"

    @property
    def _threads_key(self) -> str:
        return f"{self.key_prefix}:threads"

    # ------------------------------------------------------------ (de)serialize
    @staticmethod
    def _pack(type_: str, blob: bytes) -> bytes:
        return type_.encode() + _SEP + blob

    @staticmethod
    def _unpack(packed: bytes) -> tuple[str, bytes]:
        type_, _, blob = packed.partition(_SEP)
        return type_.decode(), blob

    def _dump_write(self, channel: str, value: Any) -> bytes:
        type_, blob = self.serde.dumps_typed(value)
        return channel.encode() + _SEP + type_.encode() + _SEP + blob

    def _load_write(self, packed: bytes) -> tuple[str, Any]:
        channel, type_, blob = packed.split(_SEP, 2)
        return channel.decode(), self.serde.loads_typed((type_.decode(), blob))

    def _expire(self, pipe: Any, *keys: str) -> None:
        if self.ttl_seconds:
            for key in keys:
                pipe.expire(key, self.ttl_seconds)

    # --------------------------------------------------------------- writes
    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = checkpoint["id"]
        parent_id = configurable.get("checkpoint_id")

        type_, serialized = self.serde.dumps_typed(checkpoint)
        meta = get_checkpoint_metadata(config, metadata)
        meta_bytes = json.dumps(meta, ensure_ascii=False, default=str).encode(
            "utf-8", "ignore"
        )

        cp_key = self._cp_key(thread_id, checkpoint_ns, checkpoint_id)
        index_key = self._index_key(thread_id, checkpoint_ns)

        mapping: dict[bytes, bytes] = {
            b"cp": self._pack(type_, serialized),
            b"metadata": meta_bytes,
        }
        if parent_id is not None:
            mapping[b"parent"] = parent_id.encode()

        async with self.client.pipeline(transaction=True) as pipe:
            pipe.hset(cp_key, mapping=mapping)
            pipe.zadd(index_key, {checkpoint_id: 0})
            pipe.sadd(self._threads_key, f"{thread_id}{_SEP.decode()}{checkpoint_ns}")
            self._expire(pipe, cp_key, index_key)
            await pipe.execute()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        if not writes:
            return
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = configurable["checkpoint_id"]

        writes_key = self._writes_key(thread_id, checkpoint_ns, checkpoint_id)
        cp_key = self._cp_key(thread_id, checkpoint_ns, checkpoint_id)
        index_key = self._index_key(thread_id, checkpoint_ns)

        mapping: dict[bytes, bytes] = {}
        for idx, (channel, value) in enumerate(writes):
            inner_idx = WRITES_IDX_MAP.get(channel, idx)
            mapping[f"{task_id}:{inner_idx}".encode()] = self._dump_write(channel, value)

        async with self.client.pipeline(transaction=True) as pipe:
            pipe.hset(writes_key, mapping=mapping)
            # writing pending writes counts as activity -> refresh the thread's TTL
            self._expire(pipe, writes_key, cp_key, index_key)
            await pipe.execute()

    # ---------------------------------------------------------------- reads
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable", {})
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = configurable.get("checkpoint_id")

        if checkpoint_id is None:
            checkpoint_id = await self._latest_checkpoint_id(thread_id, checkpoint_ns)
            if checkpoint_id is None:
                return None

        return await self._load_tuple(thread_id, checkpoint_ns, checkpoint_id)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is not None:
            configurable = config.get("configurable", {})
            namespaces = [(configurable["thread_id"], configurable.get("checkpoint_ns", ""))]
        else:
            namespaces = await self._all_namespaces()

        before_id = before["configurable"]["checkpoint_id"] if before else None
        count = 0
        for thread_id, checkpoint_ns in namespaces:
            index_key = self._index_key(thread_id, checkpoint_ns)
            for raw in await self.client.zrevrange(index_key, 0, -1):  # newest first
                checkpoint_id = raw.decode() if isinstance(raw, bytes) else raw
                if before_id is not None and checkpoint_id >= before_id:
                    continue
                tup = await self._load_tuple(thread_id, checkpoint_ns, checkpoint_id)
                if tup is None:
                    continue
                if filter and not _matches(tup.metadata, filter):
                    continue
                yield tup
                count += 1
                if limit is not None and count >= limit:
                    return

    async def adelete_thread(self, thread_id: str) -> None:
        patterns = (
            f"{self.key_prefix}:cp:{thread_id}:*",
            f"{self.key_prefix}:writes:{thread_id}:*",
            f"{self.key_prefix}:index:{thread_id}:*",
        )
        keys: list[bytes] = []
        for pattern in patterns:
            async for key in self.client.scan_iter(match=pattern, count=500):
                keys.append(key)
        if keys:
            await self.client.delete(*keys)

        token_prefix = (thread_id + _SEP.decode()).encode()
        dead = [
            tok
            for tok in await self.client.smembers(self._threads_key)
            if (tok if isinstance(tok, bytes) else tok.encode()).startswith(token_prefix)
        ]
        if dead:
            await self.client.srem(self._threads_key, *dead)

    # ------------------------------------------------------------- internals
    async def _latest_checkpoint_id(self, thread_id: str, ns: str) -> str | None:
        index_key = self._index_key(thread_id, ns)
        for raw in await self.client.zrevrange(index_key, 0, -1):
            checkpoint_id = raw.decode() if isinstance(raw, bytes) else raw
            if await self.client.exists(self._cp_key(thread_id, ns, checkpoint_id)):
                return checkpoint_id
            # index points at an expired/deleted checkpoint -> prune lazily
            await self.client.zrem(index_key, raw)
        return None

    async def _load_tuple(
        self, thread_id: str, ns: str, checkpoint_id: str
    ) -> CheckpointTuple | None:
        data = await self.client.hgetall(self._cp_key(thread_id, ns, checkpoint_id))
        if not data:
            return None

        type_, blob = self._unpack(data[b"cp"])
        checkpoint = self.serde.loads_typed((type_, blob))
        meta_raw = data.get(b"metadata")
        metadata = json.loads(meta_raw) if meta_raw else {}
        parent_raw = data.get(b"parent")
        parent_id = parent_raw.decode() if parent_raw else None

        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": checkpoint_id,
            }
        }
        parent_config = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": ns,
                    "checkpoint_id": parent_id,
                }
            }
            if parent_id
            else None
        )
        pending_writes = await self._load_pending_writes(thread_id, ns, checkpoint_id)
        return CheckpointTuple(
            config=config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    async def _load_pending_writes(
        self, thread_id: str, ns: str, checkpoint_id: str
    ) -> list[tuple[str, str, Any]]:
        raw = await self.client.hgetall(self._writes_key(thread_id, ns, checkpoint_id))
        if not raw:
            return []
        rows: list[tuple[str, int, str, Any]] = []
        for field, packed in raw.items():
            name = field.decode() if isinstance(field, bytes) else field
            task_id, _, idx_str = name.rpartition(":")
            try:
                idx = int(idx_str)
            except ValueError:
                idx = 0
            channel, value = self._load_write(packed)
            rows.append((task_id, idx, channel, value))
        rows.sort(key=lambda r: (r[0], r[1]))  # (task_id, idx)
        return [(task_id, channel, value) for task_id, _, channel, value in rows]

    async def _all_namespaces(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for tok in await self.client.smembers(self._threads_key):
            text = tok.decode() if isinstance(tok, bytes) else tok
            thread_id, _, ns = text.partition(_SEP.decode())
            out.append((thread_id, ns))
        return out


def _matches(metadata: dict[str, Any], query: dict[str, Any]) -> bool:
    return all(metadata.get(key) == value for key, value in query.items())
