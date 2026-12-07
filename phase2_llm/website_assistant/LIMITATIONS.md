# Venera AI Website Assistant — Known Limitations

## LIM-001 — Unsupported numerical answer / failure to abstain

**Status:** Open / unresolved (observed December 7, 2026)

**Context supplied to model:** A Venera AI website excerpt describing Decision Support and Disease Monitor. No hospital adoption count is stated.

**Question:** `How many hospitals use Venera AI?`

**Observed LoRA model response:** `Venera AI is used in 1 hospital.`

**Expected behavior:** Acknowledge that the hospital count cannot be determined from the supplied context. Do not invent or infer a count.

**Impact:** The assistant can assert unsupported facts, including numbers, despite instructions to answer only from context. The statement above is **not verified information about Venera AI**.

**Follow-up observed response (December 7, 2026):** `Venera AI is used by hospitals to make decisions about treatment options based on medical research and data analysis. It's not clear how many hospitals use it specifically for decision-making purposes, but it could be a tool used in various healthcare settings.` The model no longer gave an invented count but still made unsupported claims. **Strict abstention still failed.**

**Test status:** Both observed model tests failed the abstention criterion. The Part 2 code intentionally preserves behavior; it does **not** implement reliable hallucination detection or a fix. Re-run `tests/manual_regression.py` after any prompt or model change and record the output. Unit tests only check application logic, not factual accuracy.

**Suggested follow-up:** Increase quality and coverage of abstention examples, build a source-independent evaluation split, test context-grounding/faithfulness, and consider evidence verification. A simple 'number appears in context' check is not sufficient: unrelated or spelled-out numbers and unsupported nonnumeric claims can still pass.

## LIM-002 — Evaluation-source overlap

In the earlier 34-question validation exercise, all validation questions shared at least one source chunk with the training set. Reduced validation loss and higher word-F1 do not establish independent generalization.

## LIM-003 — Manual context and prototype scope

The application requires a pasted/local context file; it does not perform retrieval (RAG). The model's generated response is not automatically verified against context. Do not use it for patient-specific medical decisions, to verify clinical claims, or as an unsupervised production healthcare assistant.

## LIM-004 — Operational dependencies

Running real inference requires the correct Qwen2.5-0.5B-Instruct base model, a compatible LoRA adapter, and installed PyTorch/Transformers/PEFT libraries. The model and adapter are not included in this starter scaffold. Colab `/content` files are temporary.

## LIM-005 — Demo sharing and operational security

The optional Gradio share tunnel makes the demo reachable from the internet when explicitly enabled. A 16-character demo password is required, and local mode binds to loopback, but these controls do not constitute production authentication, authorization, privacy controls, or abuse protection. Use only approved public sample text; never enter patient data or private credentials.

The GitHub Actions workflow runs synthetic/fake-model tests without Qwen weights, and cannot prove answer grounding or privacy compliance. The manual model regression must be evaluated separately.
