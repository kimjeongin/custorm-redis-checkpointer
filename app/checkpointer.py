from contextlib import asynccontextmanager
from urllib.parse import urlparse

from glide import (
    GlideClient,
    GlideClientConfiguration,
    NodeAddress,
    ServerCredentials,
)

from .config import settings
from .valkey_checkpointer import AsyncValkeySaver


def _client_config() -> GlideClientConfiguration:
    """Build a GLIDE standalone config from the ``redis://`` URL.

    GLIDE takes host/port (not a URL), so we parse it. RESP3 is GLIDE's default.
    """
    parsed = urlparse(settings.valkey_url)
    credentials = (
        ServerCredentials(password=parsed.password, username=parsed.username or None)
        if parsed.password
        else None
    )
    db_part = (parsed.path or "").strip("/")
    return GlideClientConfiguration(
        [NodeAddress(parsed.hostname or "localhost", parsed.port or 6379)],
        credentials=credentials,
        database_id=int(db_part) if db_part.isdigit() else None,
        request_timeout=5000,
    )


@asynccontextmanager
async def make_checkpointer():
    """Create the custom Valkey checkpointer for the app's lifetime.

    This is the single seam where the checkpointer implementation is chosen:
    ``build_graph`` accepts any ``BaseCheckpointSaver``, so nothing else in the
    app changes.

    Unlike the official Redis saver there is **no ``asetup()``** — the custom
    saver speaks only core commands, so there are no RediSearch indices to
    create. We open a GLIDE (Valkey-native) client and close it on shutdown.
    """
    client = await GlideClient.create(_client_config())
    try:
        yield AsyncValkeySaver(
            client,
            ttl_seconds=settings.checkpoint_ttl_seconds,
            key_prefix=settings.checkpoint_key_prefix,
        )
    finally:
        await client.close()
