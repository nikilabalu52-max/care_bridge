import os

import httpx
from fastapi import HTTPException


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "90"))


def get_local_ai_status():
    try:
        response = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
    except httpx.RequestError:
        return {
            "ready": False,
            "model": OLLAMA_MODEL,
            "message": (
                "Local Ollama is not running. Install and start Ollama, then run "
                f"`ollama pull {OLLAMA_MODEL}`."
            ),
        }

    if response.status_code != 200:
        return {
            "ready": False,
            "model": OLLAMA_MODEL,
            "message": f"Local Ollama returned HTTP {response.status_code}.",
        }
    try:
        payload = response.json()
    except ValueError:
        return {
            "ready": False,
            "model": OLLAMA_MODEL,
            "message": "Local Ollama returned an unreadable model list.",
        }
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return {
            "ready": False,
            "model": OLLAMA_MODEL,
            "message": "Local Ollama returned an unreadable model list.",
        }
    installed_models = payload["models"]

    ready = any(
        isinstance(model, dict)
        and (model.get("name") == OLLAMA_MODEL or model.get("model") == OLLAMA_MODEL)
        for model in installed_models
    )
    return {
        "ready": ready,
        "model": OLLAMA_MODEL,
        "message": (
            f"Local AI ready ({OLLAMA_MODEL})."
            if ready
            else f"Model {OLLAMA_MODEL} is not installed. Run `ollama pull {OLLAMA_MODEL}`."
        ),
    }


def generate_local_ai_text(system_prompt, user_prompt, max_tokens=180):
    status = get_local_ai_status()
    if not status["ready"]:
        raise HTTPException(status_code=503, detail=status["message"])

    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": max_tokens},
            },
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail="Local Ollama stopped responding. Start it and try again.",
        ) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="The local AI model took too long to respond. Try again.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail="The local Ollama request failed.",
        ) from exc

    if response.status_code == 404:
        raise HTTPException(
            status_code=503,
            detail=f"Model {OLLAMA_MODEL} is not installed. Run `ollama pull {OLLAMA_MODEL}`.",
        )
    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Local Ollama returned HTTP {response.status_code}.",
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Local Ollama returned an unreadable response.",
        ) from exc
    message = payload.get("message") if isinstance(payload, dict) else None
    text = message.get("content", "").strip() if isinstance(message, dict) else ""
    if not text:
        raise HTTPException(status_code=502, detail="Local Ollama returned an empty response.")
    return text
