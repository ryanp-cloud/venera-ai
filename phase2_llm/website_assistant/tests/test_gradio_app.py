"""UI smoke test with a fake backend and no Qwen model download."""


def test_gradio_ui_constructs_without_loading_model():
    # Import is intentionally side-effect-free: no model or adapter is needed.
    from gradio_app import build_demo
    from model_service import VeneraAssistant

    fake = VeneraAssistant(generator=lambda _: "Mock answer")
    demo = build_demo(assistant=fake, default_context="Example public passage")

    # The UI must have a launch method but is never publicly launched in CI.
    assert callable(demo.launch)
    assert len(demo.blocks) >= 4
