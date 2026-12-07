"""Inference boundary tests with fakes; no torch, adapter, or GPU required."""

from contextlib import nullcontext

import pytest

from model_service import QwenLoRAGenerator, TOO_LONG, VeneraAssistant, build_messages


class FakeTensor:
    # Emulate only the tensor methods used by the generator.
    def __init__(self, data):
        self.data = data
        self.shape = (1, len(data))

    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 99

    def __init__(self, token_count):
        self.token_count = token_count
        self.last_decoded = None

    def apply_chat_template(self, messages, **kwargs):
        # Return a dictionary with a known token length.
        return {"input_ids": FakeTensor([1] * self.token_count)}

    def decode(self, tokens, skip_special_tokens=True):
        self.last_decoded = tokens
        return "  grounded response  "


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.calls = 0
        self.generation_kwargs = None

    def generate(self, **kwargs):
        self.calls += 1
        self.generation_kwargs = kwargs
        # Decoder-only output begins with the original prompt tokens.
        prompt = kwargs["input_ids"].data
        return [prompt + [77, 88]]


def make_fake_generator(token_count=10, max_tokens=20):
    # Skip __init__ so tests never load Qwen weights or GPU libraries.
    generator = object.__new__(QwenLoRAGenerator)
    generator.tokenizer = FakeTokenizer(token_count)
    generator.model = FakeModel()
    generator.torch = type("FakeTorch", (), {"inference_mode": staticmethod(nullcontext)})
    generator.max_input_tokens = max_tokens
    generator.max_new_tokens = 8
    return generator


def test_overlong_prompt_never_generates():
    generator = make_fake_generator(token_count=21, max_tokens=20)
    response = generator(build_messages("Question?", "Context text"))
    assert response == TOO_LONG
    assert generator.model.calls == 0


def test_token_limit_boundary_is_accepted_and_decodes_only_new_tokens():
    generator = make_fake_generator(token_count=20, max_tokens=20)
    response = generator(build_messages("Question?", "Context text"))
    assert response == "grounded response"
    assert generator.model.calls == 1
    assert generator.tokenizer.last_decoded == [77, 88]
    assert generator.model.generation_kwargs["max_new_tokens"] == 8
    assert generator.model.generation_kwargs["do_sample"] is False


def test_bad_adapter_fails_before_importing_model(tmp_path):
    # Missing adapters must fail quickly rather than downloading Qwen.
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        QwenLoRAGenerator(tmp_path / "missing")


@pytest.mark.parametrize("question,context,expected", [
    (None, "source", "Please enter a question."),
    ([], "source", "Please enter a question."),
    ("valid?", None, "I don't have enough website context"),
    ("valid?", [], "I don't have enough website context"),
])
def test_malformed_inputs_do_not_call_model(question, context, expected):
    assistant = VeneraAssistant(generator=lambda _: (_ for _ in ()).throw(AssertionError("called")))
    assert expected in assistant.answer_question(question, context)
