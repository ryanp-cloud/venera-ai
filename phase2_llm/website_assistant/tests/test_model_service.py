"""Fast tests: no Hugging Face downloads, model inference, or GPU required."""

from model_service import (
    MISSING_CONTEXT,
    MISSING_QUESTION,
    SYSTEM_INSTRUCTION,
    VeneraAssistant,
    build_messages,
)


def test_blank_question_never_calls_model():
    # Fail immediately if a blank question reaches the model.
    def failing_generator(messages):
        raise AssertionError("Generator should not run")

    assistant = VeneraAssistant(failing_generator)
    assert assistant.answer_question("   ", "Some context") == MISSING_QUESTION


def test_missing_context_never_calls_model():
    # The Phase 2 prototype requires the user to provide context.
    assistant = VeneraAssistant(lambda messages: "should not be called")
    assert assistant.answer_question("How many hospitals?", " ") == MISSING_CONTEXT


def test_message_template_matches_training_format():
    # Preserve the system/user structure used by the SFT dataset.
    messages = build_messages("Does it offer checks?", "Drug-interaction checks.")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_INSTRUCTION
    assert messages[1]["content"] == (
        "Context:\nDrug-interaction checks.\n\nQuestion: Does it offer checks?"
    )


def test_backend_is_injected_and_result_is_trimmed():
    # Fake model is used to test our application without large downloads.
    seen = []

    def fake_generator(messages):
        seen.append(messages)
        return "  Yes, the passage mentions drug-interaction checks.  "

    assistant = VeneraAssistant(fake_generator)
    answer = assistant.answer_question("Checks?", "Drug-interaction checks.")
    assert answer == "Yes, the passage mentions drug-interaction checks."
    assert len(seen) == 1


def test_numeric_hallucination_is_not_claimed_to_be_fixed():
    # This test DOCUMENTS the current limitation using a fake model.
    # A model can return an unsupported number even when context is supplied.
    assistant = VeneraAssistant(lambda messages: "Venera AI is used in 1 hospital.")
    answer = assistant.answer_question(
        "How many hospitals use Venera AI?",
        "Decision Support includes drug-interaction checks.",
    )
    assert answer == "Venera AI is used in 1 hospital."
    # Deliberately no 'pass' claim about factual grounding.
    # See LIMITATIONS.md for the required regression scenario.
