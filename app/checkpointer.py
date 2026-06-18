from contextlib import asynccontextmanager

from langgraph.checkpoint.redis import AsyncRedisSaver

from .config import settings


@asynccontextmanager
async def make_checkpointer():
    """Create + initialise the Redis checkpointer for the app's lifetime.

    This is the single seam to swap when building the *custom* checkpointer
    later: return a different saver here and nothing else has to change.

    ``asetup()`` creates the RediSearch indices the saver relies on; it is
    idempotent, so it is safe to call on every startup.
    """
    async with AsyncRedisSaver.from_conn_string(settings.redis_url) as checkpointer:
        await checkpointer.asetup()
        yield checkpointer
