# Venera AI Website Assistant — Phase 2, Lesson 2.6

A modular CLI and Gradio browser prototype using **Qwen2.5-0.5B-Instruct** with a saved LoRA adapter. This refactors the Colab notebook into testable Python modules. Source evidence must be provided manually; RAG is reserved for Phase 3.

## Files

- `model_service.py` — prompt building, input validation, lazy Qwen/LoRA model loader, inference
- `app.py` — command-line entry point, one-question and interactive modes
- `gradio_app.py` — browser interface for questions and manually supplied website context
- `launch_config.py` — fail-closed public-sharing settings, with 16-character minimum demo password
- `tests/test_model_service.py` — input/prompt tests with a fake generator
- `tests/test_inference_boundaries.py` — fake-tokenizer inference limits and missing-adapter checks
- `tests/test_launch_config.py` — public-share authentication and localhost safety checks
- `tests/test_cli.py` — CLI smoke tests with injected fake backend
- `tests/test_gradio_app.py` — UI construction smoke test without model weights
- `tests/test_repository_hygiene.py` — source-file and limitations-document checks
- `tests/manual_regression.py` — real-model grounded/unsupported question comparison
- `LIMITATIONS.md` — known hallucination / abstention failure and evaluation limitations
- `sample_context.txt` — public-example training context (not clinical advice)
- `requirements.txt` — minimal libraries

## In Google Colab

1. Use the project folder at `/content/drive/MyDrive/Venera_AI/1_code/venera_assistant_part2/`, or copy it to `/content/venera_assistant_part2/`.
2. Upload/extract the adapter so its `adapter_config.json` is at `/content/venera_lora/adapter/adapter_config.json`.
3. Change working directory to your project folder (e.g. `%cd /content/drive/MyDrive/Venera_AI/1_code/venera_assistant_part2`).
4. Install: `%pip install -r requirements.txt` (avoid upgrading installed packages unnecessarily if already working).
5. Automated tests: `!python -m pytest -q` (27 locally passing checks before PR review; see GitHub Actions for branch CI results).
6. Real inference (may download the base model):

```bash
python app.py --adapter-dir /content/venera_lora/adapter \
  --context-file sample_context.txt \
  --question "Does Venera AI offer drug-interaction checks?"
```

7. Known failure regression:

```bash
python tests/manual_regression.py --adapter-dir /content/venera_lora/adapter
```

8. Interactive CLI: omit the `--question` argument and enter questions until `exit`.

## Gradio demo

The Gradio UI uses the same inference service as the CLI. It starts locally with sharing disabled. If you deliberately enable Colab sharing, only use approved public sample text and set an access password. Do not enter private health data or secrets.

```bash
python gradio_app.py

# Optional Colab share link (only for approved public sample context):
export VENERA_SHARE=true
export VENERA_DEMO_PASSWORD='use-a-unique-secret'
python gradio_app.py
```

Do not use this model as a clinical or production assistant. Gradio's simple password protection is not a production security system.

## Current safety/quality status

**Not production ready.** One real test stated `Venera AI is used in 1 hospital` without evidence. A later test avoided a precise count but still made unsupported claims about hospital use. Both fail the abstention criterion; the model has not been fixed. See [LIMITATIONS.md](LIMITATIONS.md). Do not present generated claims as verified information about Venera AI or use this assistant for clinical decision-making.

## GitHub workflow

This application is tracked under `phase2_llm/website_assistant/` in `ryanp-cloud/venera-ai`. The repository also contains `.github/workflows/website-assistant-ci.yml`, which runs lightweight tests on PRs without downloading Qwen or using GPU resources. Do not commit the LoRA adapter, tokens, credentials, temporary files, or any confidential source material without approval. Commit the code, tests, README, and limitations note via a feature branch and pull request.


## Merge-readiness gates

- GitHub Actions must complete on the PR for both Python 3.11 and 3.13.
- CI checks syntax, 27 unit/UI/CLI tests, and disallows obvious committed secret/model-artifact filenames.
- Manually inspect the diff for sensitive text; filename checks cannot detect every secret.
- Real-model generation is **not** exercised in CI because the adapter is intentionally excluded. The manual abstention regression remains failing, so merging this prototype does **not** make it safe for clinical use or unsupervised public deployment.
