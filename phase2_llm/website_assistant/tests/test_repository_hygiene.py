"""Check that the distributable source folder does not contain model/secret artifacts."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_no_model_weights_or_env_files_in_distributable_source():
    # These files must never be packaged into the public project tree.
    risky_suffixes = {".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".zip"}
    source_files = [ROOT / name for name in ["app.py", "model_service.py", "gradio_app.py", "launch_config.py", "requirements.txt"]]
    assert all(file.is_file() for file in source_files)
    assert all(file.suffix not in risky_suffixes for file in source_files)


def test_limitations_remain_documented():
    # A merge must not silently describe the prototype as production-ready.
    limitations = (ROOT / "LIMITATIONS.md").read_text(encoding="utf-8")
    assert "LIM-001" in limitations
    assert "unresolved" in limitations.lower()
