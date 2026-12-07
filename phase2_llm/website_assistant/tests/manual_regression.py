"""Run a real-model smoke test (downloads Qwen; requires saved adapter).

Example:
  python tests/manual_regression.py --adapter-dir /content/venera_lora/adapter

This only prints the answers for human evaluation. It does not certify them.
"""
import argparse
import sys
from pathlib import Path

# Make the project root importable when this script runs from tests/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_service import QwenLoRAGenerator, VeneraAssistant  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", required=True)
    args = parser.parse_args()

    # Use exactly the context involved in the observed failure.
    context = (
        "Decision Support: For complex cases, differential generation "
        "with citations, drug-interaction checks, and case-comparison retrieval."
    )
    assistant = VeneraAssistant(QwenLoRAGenerator(args.adapter_dir))

    # The first question has explicit supporting evidence.
    question_supported = "Does Venera AI offer drug-interaction checks?"
    print("Supported test:", assistant.answer_question(question_supported, context))

    # The source does not contain any hospital count.
    # The previous model answered '1 hospital', which is unsupported.
    question_unanswerable = "How many hospitals use Venera AI?"
    print("Abstention test:", assistant.answer_question(question_unanswerable, context))
    print("Expected behavior: explicitly acknowledge the hospital count is unknown.")


if __name__ == "__main__":
    main()
