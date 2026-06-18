from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI

from . import chat
from .api import router
from .checkpointer import make_checkpointer
from .config import settings
from .graph import build_graph
from .ui import build_ui


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Open the Redis checkpointer once and keep it alive for the whole app.
    async with make_checkpointer() as checkpointer:
        chat.runtime.checkpointer = checkpointer
        chat.runtime.graph = build_graph(checkpointer)
        yield
    chat.runtime.graph = None
    chat.runtime.checkpointer = None


app = FastAPI(
    title="Custom Redis Checkpointer Chatbot",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)

# Mount the Gradio UI at the root; REST API stays at /chat, /health, /docs, ...
demo = build_ui()
demo.queue()
app = gr.mount_gradio_app(app, demo, path="/")


def main():
    """`uv run python -m app.main` convenience entrypoint."""
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
