"""Text generation through Gemini, Groq, or local Ollama."""

import logging
from time import sleep
from typing import Any
from urllib.parse import quote

import requests
from pydantic import SecretStr

from src.config import Settings, load_settings

LOGGER = logging.getLogger(__name__)
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
ATTEMPTS = 3
CONNECT_TIMEOUT_SECONDS = 3


class LLMError(RuntimeError):
    """A provider request failed or returned unusable output."""


def _require_key(value: SecretStr | None, name: str) -> str:
    if value is None:
        raise LLMError(f"Set {name} in the environment or repo .env.")
    return value.get_secret_value()


def _post(
    provider: str,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    read_timeout_seconds: int,
) -> dict[str, Any]:
    for attempt in range(ATTEMPTS):
        try:
            response = requests.post(
                url, json=payload, headers=headers,
                timeout=(CONNECT_TIMEOUT_SECONDS, read_timeout_seconds), allow_redirects=False
            )
        except requests.RequestException as error:
            transient = isinstance(error, (requests.Timeout, requests.ConnectionError))
            transient = transient and not isinstance(error, requests.exceptions.SSLError)
            if transient and attempt + 1 < ATTEMPTS:
                sleep(2**attempt)
                continue
            detail = type(error).__name__
            raise LLMError(
                f"{provider} transport failed before an HTTP response ({detail})."
            ) from None
        status = response.status_code
        if 200 <= status < 300:
            try:
                data = response.json()
            except ValueError:
                raise LLMError(f"{provider} returned an invalid JSON response envelope.") from None
            if not isinstance(data, dict):
                raise LLMError(f"{provider} returned an unexpected response envelope.")
            return data

        if status in {408, 429, 500, 502, 503, 504} and attempt + 1 < ATTEMPTS:
            delay = 2**attempt
            LOGGER.warning("%s returned HTTP %d. Retrying in %ds.", provider, status, delay)
            sleep(delay)
            continue
        raise LLMError(f"{provider} generation failed with HTTP {status}. Check access, model, or quota.")
    raise AssertionError("The request loop must return or raise on its final attempt.")


def _generate(
    prompt: str,
    system: str | None,
    json_mode: bool,
    settings: Settings,
    json_schema: dict[str, Any] | None = None,
) -> str:
    if not prompt.strip():
        raise ValueError("Generation requires a non-empty prompt.")
    provider = settings.llm_provider
    headers: dict[str, str] = {}
    payload: dict[str, Any]
    key = None
    if provider == "gemini":
        key = _require_key(settings.gemini_api_key, "GEMINI_API_KEY")
        headers["x-goog-api-key"] = key
        model = quote(settings.gemini_model, safe="")
        url = f"{GEMINI_ENDPOINT}/{model}:generateContent"
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            payload["generationConfig"] = {"responseMimeType": "application/json"}
    elif provider == "groq":
        key = _require_key(settings.groq_api_key, "GROQ_API_KEY")
        headers["Authorization"] = f"Bearer {key}"
        url = GROQ_ENDPOINT
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        payload = {"model": settings.groq_model, "messages": messages}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
    else:
        url = settings.ollama_url
        payload = {
            "model": settings.ollama_model, "prompt": prompt,
            "stream": False, "options": {"temperature": 0},
        }
        if system:
            payload["system"] = system
        if json_mode:
            payload["format"] = json_schema if json_schema is not None else "json"

    read_timeout_seconds = (
        settings.ollama_read_timeout_seconds
        if provider == "ollama" else settings.llm_read_timeout_seconds
    )
    data = _post(provider, url, payload, headers, read_timeout_seconds)
    try:
        if provider == "gemini":
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        elif provider == "groq":
            text = data["choices"][0]["message"]["content"]
        else:
            text = data["response"]
    except (KeyError, IndexError, TypeError, AttributeError):
        raise LLMError(f"{provider} response contained no usable generated text.") from None
    if not isinstance(text, str) or not text.strip():
        raise LLMError(f"{provider} response contained no usable generated text.")
    if key and key in text:
        raise LLMError(f"{provider} response contained a credential and was discarded.")
    return text.strip()


def generate(
    prompt: str,
    system: str | None = None,
    json_mode: bool = False,
    json_schema: dict[str, Any] | None = None,
) -> str:
    """Generate text using the provider configured in the environment."""
    return _generate(prompt, system, json_mode, load_settings(), json_schema)


def generate_text(prompt: str) -> str:
    """Preserve the original local Ollama entry point."""
    return _generate(prompt, None, False, load_settings().model_copy(update={"llm_provider": "ollama"}))


def main() -> None:
    print(generate_text("Explain fact verification in one short sentence."))


if __name__ == "__main__":
    main()
