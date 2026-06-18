from contextlib import asynccontextmanager

from redis.asyncio import Redis

from .config import settings
from .valkey_checkpointer import AsyncValkeySaver


@asynccontextmanager
async def make_checkpointer():
    """Create the custom Valkey checkpointer for the app's lifetime.

    This is the single seam where the checkpointer implementation is chosen:
    ``build_graph`` accepts any ``BaseCheckpointSaver``, so nothing else in the
    app changes.

    Unlike the official Redis saver there is **no ``asetup()``** — the custom
    saver speaks only core commands, so there are no RediSearch indices to
    create. We open a RESP3 connection with raw bytes (the saver stores
    serialized blobs) and close it on shutdown.
    """
    client = Redis.from_url(
        settings.valkey_url,
        protocol=3,  # RESP3
        decode_responses=False,  # we store/read raw serialized bytes
    )
    try:
        yield AsyncValkeySaver(
            client,
            ttl_seconds=settings.checkpoint_ttl_seconds,
            key_prefix=settings.checkpoint_key_prefix,
        )
    finally:
        await client.aclose()
