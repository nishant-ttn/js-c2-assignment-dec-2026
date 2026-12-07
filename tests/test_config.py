"""Local-only guarantees: no cloud model tags, no non-local hosts, no provider SDKs."""

from pathlib import Path

import pytest

from app.config import ConfigError, load_settings, validate_model_name, validate_ollama_host, ROOT

BANNED_PACKAGES = (
    "openai", "anthropic", "cohere", "voyageai", "google-generativeai",
    "sentence-transformers", "torch", "huggingface-hub",
)


def test_cloud_model_tags_are_rejected():
    with pytest.raises(ConfigError):
        validate_model_name("minimax-m2.5:cloud")
    with pytest.raises(ConfigError):
        validate_model_name("gpt-oss-cloud")


def test_local_model_tags_are_accepted():
    assert validate_model_name("llama3.1:8b") == "llama3.1:8b"
    assert validate_model_name("nomic-embed-text") == "nomic-embed-text"


@pytest.mark.parametrize(
    "url",
    ["http://localhost:11434", "http://127.0.0.1:11434", "http://host.docker.internal:11434"],
)
def test_local_ollama_hosts_are_accepted(url):
    assert validate_ollama_host(url) == url


@pytest.mark.parametrize(
    "url",
    ["https://api.openai.com", "http://ollama.example.com:11434", "file:///etc/passwd"],
)
def test_non_local_ollama_hosts_are_rejected(url):
    with pytest.raises(ConfigError):
        validate_ollama_host(url)


def test_load_settings_rejects_cloud_model_from_env():
    with pytest.raises(ConfigError):
        load_settings({"CHAT_MODEL": "minimax-m2.5:cloud"})


def test_load_settings_rejects_unknown_chunk_mode():
    with pytest.raises(ConfigError):
        load_settings({"CHUNK_MODE": "paragraph"})


def test_default_settings_are_local():
    settings = load_settings({})
    assert settings.ollama_host == "http://localhost:11434"
    assert settings.chat_model == "llama3.1:8b"
    assert settings.embed_model == "nomic-embed-text"


def test_requirements_have_no_provider_sdks():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    packages = [
        line.split("==")[0].strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    for banned in BANNED_PACKAGES:
        assert banned not in packages, f"provider SDK not allowed: {banned}"


def test_env_example_has_no_provider_keys_or_cloud_models():
    lines = Path(ROOT / ".env.example").read_text(encoding="utf-8").lower().splitlines()
    for marker in ("openai_api_key", "anthropic_api_key"):
        assert not any(line.startswith(marker) for line in lines)
    for line in lines:
        if line.startswith(("chat_model=", "embed_model=")):
            assert "cloud" not in line
