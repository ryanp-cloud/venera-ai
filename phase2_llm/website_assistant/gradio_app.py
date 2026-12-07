
"""Browser interface for the Venera AI website assistant."""

import os
from pathlib import Path

import gradio as gr

# Import the reusable model and assistant classes
# developed in Lesson 2.6 Part 2.
from model_service import QwenLoRAGenerator, VeneraAssistant


# Identify the saved LoRA adapter.
ADAPTER_DIR = Path(
    os.environ.get(
        "VENERA_ADAPTER_DIR",
        "/content/venera_lora/adapter"
    )
)

# Locate the sample context relative to this script.
PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_CONTEXT = (
    PROJECT_DIR / "sample_context.txt"
).read_text(encoding="utf-8")


# Load the base model and LoRA adapter only once.
# Subsequent questions reuse the same loaded weights.
generator = QwenLoRAGenerator(
    adapter_dir=ADAPTER_DIR
)

# Connect the model generator to our application service.
assistant = VeneraAssistant(generator=generator)


def respond(question: str, context: str) -> str:
    """Generate a model answer using the supplied context."""

    # Delegate input validation, prompt building,
    # and inference to our existing service.
    return assistant.answer_question(question, context)


# Construct the browser interface.
with gr.Blocks(
    title="Venera AI Assistant",
    analytics_enabled=False
) as demo:

    gr.Markdown("# Venera AI — Website Assistant")

    gr.Markdown(
        "Experimental fine-tuned Qwen assistant. "
        "**Responses are not fact-verified.** "
        "Do not enter private health information."
    )

    # Let users provide website evidence.
    context_box = gr.Textbox(
        label="Website context",
        value=DEFAULT_CONTEXT,
        lines=7
    )

    # Let users type a question about that evidence.
    question_box = gr.Textbox(
        label="Your question",
        placeholder="Ask about Venera AI...",
        lines=2
    )

    # Create the button that triggers inference.
    ask_button = gr.Button(
        "Ask Venera AI",
        variant="primary"
    )

    # Display the model response in a read-only field.
    answer_box = gr.Textbox(
        label="Assistant response",
        lines=5,
        interactive=False
    )

    # Connect the browser button to our Python function.
    ask_button.click(
        fn=respond,
        inputs=[question_box, context_box],
        outputs=answer_box,
        concurrency_limit=1
    )

    # Display the known limitation inside the application.
    gr.Markdown(
        "**Known limitation (LIM-001):** The model may "
        "generate unsupported facts instead of abstaining."
    )


# Launch only when executed as the main program.
if __name__ == "__main__":

    # Sharing is disabled by default outside Colab.
    share = os.getenv("VENERA_SHARE", "false").lower() == "true"

    # Require password protection when sharing publicly.
    password = os.getenv("VENERA_DEMO_PASSWORD")

    if share and not password:
        raise RuntimeError(
            "Set VENERA_DEMO_PASSWORD before enabling sharing."
        )

    # Start the Gradio application.
    demo.launch(
        share=share,
        auth=("demo", password) if share else None,
        debug=True
    )
