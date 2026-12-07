"""Gradio browser UI for the Venera AI experimental website assistant.

The model is loaded only when launched, not when this module is imported.
"""

import os
from pathlib import Path

from launch_config import resolve_launch_settings
from model_service import QwenLoRAGenerator, VeneraAssistant

PROJECT_DIR = Path(__file__).resolve().parent


def build_demo(assistant: VeneraAssistant, default_context: str):
    """Construct the UI with an injected assistant for testability."""
    import gradio as gr

    def respond(question: str, context: str) -> str:
        # All validation and model inference remain in the reusable service.
        return assistant.answer_question(question, context)

    with gr.Blocks(title="Venera AI Assistant", analytics_enabled=False) as demo:
        gr.Markdown("# Venera AI — Website Assistant")
        gr.Markdown(
            "**Experimental demo — responses are not fact-verified.** "
            "Do not enter private health information or use for clinical decisions."
        )

        # The user supplies both the evidence and the question (no RAG yet).
        context_box = gr.Textbox(
            label="Website context", value=default_context, lines=7
        )
        question_box = gr.Textbox(
            label="Your question", placeholder="Ask about Venera AI...", lines=2
        )
        ask_button = gr.Button("Ask Venera AI", variant="primary")
        answer_box = gr.Textbox(
            label="Assistant response", lines=5, interactive=False
        )

        # Limit concurrent inference to one request for this small prototype.
        ask_button.click(
            fn=respond,
            inputs=[question_box, context_box],
            outputs=answer_box,
            concurrency_limit=1,
        )
        gr.Markdown(
            "**LIM-001 (open):** Model can produce unsupported facts instead of "
            "abstaining; answers are not evidence-verified."
        )
    return demo


def main() -> None:
    # Validate sharing credentials BEFORE loading any large model weights.
    launch_settings = resolve_launch_settings()

    # Keep adapter weights outside Git; load the approved local adapter.
    adapter_dir = Path(
        os.environ.get("VENERA_ADAPTER_DIR", "/content/venera_lora/adapter")
    )
    backend = QwenLoRAGenerator(adapter_dir=adapter_dir)
    assistant = VeneraAssistant(generator=backend)

    # Use a local, example-only context, not private patient records.
    context = (PROJECT_DIR / "sample_context.txt").read_text(encoding="utf-8")
    demo = build_demo(assistant=assistant, default_context=context)
    demo.launch(**launch_settings)


if __name__ == "__main__":
    main()
