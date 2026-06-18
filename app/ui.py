import uuid

import gradio as gr

from . import chat


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Redis Checkpointer Chatbot", fill_height=True) as demo:
        gr.Markdown(
            "# 🤖 Redis Checkpointer Chatbot\n"
            "FastAPI + LangChain + LangGraph + Ollama. 멀티턴 메모리는 직접 만든 "
            "**Valkey 체크포인터**가 `thread_id` 단위로 관리합니다."
        )

        # Callable default -> a fresh thread_id per browser session.
        thread_id = gr.State(value=_new_id)

        with gr.Row():
            thread_box = gr.Textbox(
                label="Thread ID (대화 세션 = Redis 메모리 키)",
                interactive=False,
                scale=4,
            )
            new_btn = gr.Button("🔄 새 대화", scale=1, variant="secondary")

        # Gradio 6 uses the OpenAI-style messages format by default.
        chatbot = gr.Chatbot(height=460)
        with gr.Row():
            msg = gr.Textbox(
                placeholder="메시지를 입력하고 Enter…",
                show_label=False,
                scale=8,
                autofocus=True,
            )
            send = gr.Button("전송", variant="primary", scale=1)

        demo.load(lambda tid: tid, inputs=thread_id, outputs=thread_box)

        def new_conversation():
            tid = _new_id()
            return tid, tid, []

        new_btn.click(new_conversation, outputs=[thread_id, thread_box, chatbot])

        async def respond(message, history, tid):
            message = (message or "").strip()
            if not message:
                yield "", history
                return
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": "_🤔 생각 중…_"},
            ]
            async for partial in chat.astream_answer(tid, message):
                history[-1]["content"] = partial
                yield "", history

        msg.submit(respond, [msg, chatbot, thread_id], [msg, chatbot])
        send.click(respond, [msg, chatbot, thread_id], [msg, chatbot])

    return demo
