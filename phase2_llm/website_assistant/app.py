"""Command-line entry point for the Venera AI website assistant.

Run from the project folder:
python app.py --adapter-dir /content/venera_lora/adapter \
    --context-file sample_context.txt --question "Does it offer drug-interaction checks?"
"""

import argparse
from pathlib import Path

from model_service import QwenLoRAGenerator, VeneraAssistant


def main() -> None:
    # Parse the paths and optional question supplied on the command line.
    parser = argparse.ArgumentParser(description="Venera AI prototype (not production ready)")
    parser.add_argument("--adapter-dir", required=True, help="Extracted PEFT adapter folder")
    parser.add_argument("--context-file", required=True, help="UTF-8 website text file")
    parser.add_argument("--question", help="Question to answer (otherwise use interactive mode)")
    args = parser.parse_args()

    # Check the context file before spending time loading Qwen.
    context_file = Path(args.context_file)
    if not context_file.is_file():
        parser.error(f"Context file not found: {context_file}")
    context = context_file.read_text(encoding="utf-8")

    # Initialize the heavyweight model ONCE for repeated questions.
    backend = QwenLoRAGenerator(adapter_dir=args.adapter_dir)
    assistant = VeneraAssistant(generator=backend)

    if args.question:
        # One-question mode is useful for scripts and manual regression tests.
        print(assistant.answer_question(args.question, context))
        return

    print("Venera AI prototype. Enter a question or 'exit' to quit.")
    print("WARNING: Generated claims are not automatically verified against context.")

    while True:
        # Interactive mode reuses the already loaded model.
        question = input("\nQuestion> ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        print("Assistant>", assistant.answer_question(question, context))


if __name__ == "__main__":
    main()
