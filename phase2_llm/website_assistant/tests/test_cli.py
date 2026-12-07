"""CLI smoke tests with monkeypatched model startup (no real weights)."""

import sys

import pytest

import app


def test_missing_context_file_is_rejected_before_model_load(monkeypatch, tmp_path):
    def fail_if_model_loaded(*args, **kwargs):
        raise AssertionError("Model must not load with missing context file")

    monkeypatch.setattr(app, "QwenLoRAGenerator", fail_if_model_loaded)
    monkeypatch.setattr(sys, "argv", ["app.py", "--adapter-dir", "ignored", "--context-file", str(tmp_path / "missing.txt")])
    with pytest.raises(SystemExit) as exc:
        app.main()
    assert exc.value.code == 2


def test_cli_one_question_uses_supplied_context(monkeypatch, tmp_path, capsys):
    ctx_file = tmp_path / "context.txt"
    ctx_file.write_text("Evidence: drug-interaction checks", encoding="utf-8")
    monkeypatch.setattr(app, "QwenLoRAGenerator", lambda adapter_dir: lambda _: " Answer from fake ")
    monkeypatch.setattr(sys, "argv", ["app.py", "--adapter-dir", "unused", "--context-file", str(ctx_file), "--question", "Feature?"])
    app.main()
    assert capsys.readouterr().out.strip() == "Answer from fake"
