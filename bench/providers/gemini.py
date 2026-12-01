"""Google's generateContent format: Gemini on Vertex AI (signed in through gcloud) or on the Gemini API (with a key).

The provider's entry gives the whole address under `url`, with {model} in it and any other {name} it needs. A name is
filled from the entry itself (location: global) or from .env through an entry that ends in _env (project_env: GEMINI_PROJECT).
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

from . import adapter, key, merge, post_json

_token = {"value": None, "at": 0.0}
_lock = threading.Lock()


def _gcloud_token(provider: dict, fresh: bool = False) -> str:
    """A short-lived sign-in token from the gcloud login on this machine. Kept for 40 minutes."""
    with _lock:
        if fresh or not _token["value"] or time.time() - _token["at"] > 2400:
            command = ["gcloud", "auth", "print-access-token"]
            account = os.environ.get(provider.get("account_env", ""), "")
            if account:
                command.append("--account=" + account)
            done = subprocess.run(command, capture_output=True, text=True, timeout=60)
            if done.returncode != 0 or not done.stdout.strip():
                raise RuntimeError("no Google sign-in token: run 'gcloud auth login'")
            _token.update(value=done.stdout.strip(), at=time.time())
        return _token["value"]


def _address(provider: dict, model: dict) -> str:
    names = {k: v for k, v in provider.items() if isinstance(v, str)}
    names.update({k[:-4]: key(provider, k) for k in provider if k.endswith("_env") and k not in ("api_key_env", "account_env")})
    return provider["url"].format(model=model["id"], **names)


@adapter("gemini", owns=("contents", "systemInstruction"))
def send(provider: dict, model: dict, system: str | None, messages: list[dict], options: dict) -> dict:
    body = {"contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages],
            "generationConfig": {"maxOutputTokens": model.get("max_tokens", 8000)}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    body = merge(body, model.get("request"))               # the model's own settings, as models.yaml writes them
    url = _address(provider, model)
    if provider.get("auth") == "gcloud":
        try:
            data = post_json(url, {"Authorization": "Bearer " + _gcloud_token(provider)}, body, options["timeout"])
        except RuntimeError as e:
            if "error 401" not in str(e):
                raise
            data = post_json(url, {"Authorization": "Bearer " + _gcloud_token(provider, fresh=True)}, body, options["timeout"])   # the token had run out
    else:
        data = post_json(url, {provider.get("api_key_header", "x-goog-api-key"): key(provider)}, body, options["timeout"])
    candidate = (data.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    usage = data.get("usageMetadata", {})
    return {"text": "".join(p.get("text", "") for p in parts if not p.get("thought")),
            "stop": candidate.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason"),
            "usage": {"input": usage.get("promptTokenCount", 0),
                      "output": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
                      "read_from_cache": usage.get("cachedContentTokenCount", 0)}}
