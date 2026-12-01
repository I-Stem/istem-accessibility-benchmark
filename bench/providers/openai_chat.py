"""The OpenAI chat format (/chat/completions), which OpenAI, Azure and most hosted and local model servers speak."""

from __future__ import annotations

from . import adapter, key, merge, post_json


@adapter("openai-chat", owns=("model", "messages"))
def send(provider: dict, model: dict, system: str | None, messages: list[dict], options: dict) -> dict:
    body = {"model": model["id"], "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            provider.get("max_tokens_field", "max_tokens"): model.get("max_tokens", 8000)}
    body = merge(body, model.get("request"))               # the model's own settings, as models.yaml writes them
    headers = {}
    secret = key(provider)
    if secret:
        header = provider.get("api_key_header", "Authorization")
        headers[header] = f"Bearer {secret}" if header == "Authorization" else secret
    base = provider.get("base_url") or key(provider, "base_url_env")
    data = post_json(base.rstrip("/") + "/chat/completions", headers, body, options["timeout"])
    choice = data["choices"][0]
    usage = data.get("usage", {})
    return {"text": choice["message"].get("content") or "", "stop": choice.get("finish_reason"),
            "usage": {"input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0),
                      "read_from_cache": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}}
