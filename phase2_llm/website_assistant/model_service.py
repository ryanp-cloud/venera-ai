"""Core inference service for the Venera AI website-assistant prototype.

The service uses supplied context only. Its generated answers are NOT verified.
See LIMITATIONS.md for an observed unsupported hospital-count response.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

# Match the grounding instruction used for the Venera AI SFT dataset.
SYSTEM_INSTRUCTION = (
    "You are an assistant on the Venera AI website. "
    "Answer using only the context provided. "
    "If the context does not support an answer, "
    "say so and offer what you can help with instead."
)

MISSING_QUESTION = "Please enter a question."
MISSING_CONTEXT = (
    "I don't have enough website context to answer that question. "
    "Please provide a relevant passage."
)
TOO_LONG = "The supplied context is too long for this prototype. Please shorten it."


def build_messages(question: str, context: str) -> list[dict[str, str]]:
    """Build a chat in the same system/user format as fine-tuning."""
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": f"Context:\n{context.strip()}\n\nQuestion: {question.strip()}",
        },
    ]


class VeneraAssistant:
    """Validate user input and delegate generation to a replaceable backend.

    Dependency injection makes unit tests fast: they can use a fake generator
    instead of downloading Qwen or a LoRA adapter.
    """

    def __init__(self, generator: Callable[[list[dict[str, str]]], str]):
        self.generator = generator

    def answer_question(self, question: str, context: str) -> str:
        """Return a generated answer, or an input-validation message.

        IMPORTANT: A generated answer is not proof of factual grounding.
        """
        # Reject blank questions before sending them to the model.
        if not isinstance(question, str) or not question.strip():
            return MISSING_QUESTION

        # A manual context is required until Phase 3 adds retrieval.
        if not isinstance(context, str) or not context.strip():
            return MISSING_CONTEXT

        # Reuse the same message formatting throughout the application.
        messages = build_messages(question, context)
        return self.generator(messages).strip()


class QwenLoRAGenerator:
    """Load Qwen + a saved PEFT adapter once, then handle many prompts."""

    def __init__(
        self,
        adapter_dir: str | Path,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        max_input_tokens: int = 1888,
        max_new_tokens: int = 160,
    ):
        # Check the adapter BEFORE importing heavyweight model libraries.
        # This makes missing-weights failures fast, clear, and testable on CPU.
        adapter_dir = Path(adapter_dir)
        if not (adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Missing {adapter_dir / 'adapter_config.json'}. "
                "Upload and extract your trained LoRA adapter first."
            )

        # Keep tests independent of model downloads and GPU availability.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        # Reject invalid token budgets rather than launching unpredictable inference.
        if max_input_tokens <= 0 or max_new_tokens <= 0:
            raise ValueError("Token budgets must be positive integers.")

        # Store inference settings on the instance for repeated questions.
        self.torch = torch
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens

        # CPU avoids a mandatory Colab T4; GPU is faster if available.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        # Load the original Qwen tokenizer and frozen base weights.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
        )

        # Attach ONLY the adapter trained in Lesson 2.4.
        self.model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        self.model = self.model.to(device)
        self.model.eval()  # Disable training-specific behavior.

    def __call__(self, messages: list[dict[str, str]]) -> str:
        # Convert chat messages to token IDs in Qwen's chat format.
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Move every input tensor to the same device as Qwen.
        inputs = {key: value.to(self.model.device) for key, value in encoded.items()}
        input_length = inputs["input_ids"].shape[1]

        # Prevent silent truncation or unbounded inference inputs.
        if input_length > self.max_input_tokens:
            return TOO_LONG

        # Generate deterministically; do not update LoRA parameters.
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decoder-only models return prompt + generated tokens.
        new_tokens = outputs[0][input_length:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
