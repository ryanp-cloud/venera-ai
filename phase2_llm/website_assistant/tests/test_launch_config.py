"""Safety checks for optional public Gradio sharing (no model required)."""

import pytest

from launch_config import resolve_launch_settings


def test_local_mode_is_default_and_loopback_only():
    # Without VENERA_SHARE=true, the app must not create a public tunnel.
    settings = resolve_launch_settings({})
    assert settings["share"] is False
    assert settings["auth"] is None
    assert settings["server_name"] == "127.0.0.1"
    assert settings["show_error"] is False


def test_password_is_not_used_in_local_mode():
    # Local mode does not rely on demo credentials.
    settings = resolve_launch_settings({"VENERA_DEMO_PASSWORD": "some-secret"})
    assert settings["auth"] is None


@pytest.mark.parametrize("password", ["", "short", "123456789012345"])
def test_public_share_requires_strong_password(password):
    # A public URL must not be exposed without a 16+-character password.
    with pytest.raises(RuntimeError, match="16 characters"):
        resolve_launch_settings({"VENERA_SHARE": "true", "VENERA_DEMO_PASSWORD": password})


def test_public_share_uses_password_and_local_bind():
    secret = "correct-horse-battery-staple"
    settings = resolve_launch_settings(
        {"VENERA_SHARE": "true", "VENERA_DEMO_PASSWORD": secret}
    )
    assert settings["share"] is True
    assert settings["auth"] == ("demo", secret)
    assert settings["server_name"] == "127.0.0.1"


@pytest.mark.parametrize("flag", ["1", "yes", "oops", "false-ish"])
def test_ambiguous_share_configuration_fails_closed(flag):
    with pytest.raises(ValueError, match="VENERA_SHARE"):
        resolve_launch_settings({"VENERA_SHARE": flag})
