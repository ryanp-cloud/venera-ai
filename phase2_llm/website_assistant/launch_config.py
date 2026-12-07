"""Fail-closed settings for the optional, non-production Gradio demo.

No GPU, model weights or Gradio import is required to test this module.
"""

from __future__ import annotations

import os
from collections.abc import Mapping


def resolve_launch_settings(environment: Mapping[str, str] | None = None) -> dict:
    """Choose explicit sharing, credentials and loopback-only local binding.

    Setting VENERA_SHARE=true creates a public tunnel. It therefore requires a
    reasonably strong password; this is NOT production authentication.
    """
    env = os.environ if environment is None else environment
    share_text = env.get("VENERA_SHARE", "false").strip().lower()

    # Fail closed on typos instead of accidentally exposing the demo.
    if share_text not in {"true", "false"}:
        raise ValueError("VENERA_SHARE must be 'true' or 'false'.")

    share = share_text == "true"
    password = env.get("VENERA_DEMO_PASSWORD", "")

    if share and len(password) < 16:
        raise RuntimeError(
            "VENERA_SHARE=true requires VENERA_DEMO_PASSWORD "
            "with at least 16 characters."
        )

    # Gradio runs locally by default. When shared, Gradio itself handles
    # the outbound tunnel; we do not bind a public network interface.
    return {
        "share": share,
        "auth": ("demo", password) if share else None,
        "server_name": "127.0.0.1",
        "debug": False,
        "show_error": False,
    }
