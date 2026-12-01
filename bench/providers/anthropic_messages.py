"""The Anthropic Messages API, through the official SDK."""

from __future__ import annotations

from . import adapter, key

_clients: dict = {}


def _client(provider: dict, timeout: float):
    import anthropic
    made = (provider["name"], timeout)
    if made not in _clients:
        extra = {"base_url": provider["base_url"]} if provider.get("base_url") else {}
        _clients[made] = anthropic.Anthropic(api_key=key(provider), timeout=float(timeout), **extra)
    return _clients[made]


@adapter("anthropic-messages", owns=("model", "system", "messages", "max_tokens"))
def send(provider: dict, model: dict, system: str | None, messages: list[dict], options: dict) -> dict:
    import anthropic
    request = dict(model=model["id"], max_tokens=model.get("max_tokens", 8000), messages=messages)
    if system:
        request["system"] = system
    if options.get("cache") and provider.get("prompt_cache"):
        # The same words are sent, marked so that text already sent in this conversation, or in another conversation
        # of the same task, is read from the cache. This changes the cost, not the reply.
        mark = {"cache_control": {"type": "ephemeral"}}
        marked = [dict(m) for m in messages]
        marked[-1]["content"] = [{"type": "text", "text": marked[-1]["content"], **mark}]
        request["messages"] = marked
        if system:
            request["system"] = [{"type": "text", "text": system, **mark}]
    request.update(model.get("request") or {})            # the model's own settings, as models.yaml writes them
    try:
        with _client(provider, options["timeout"]).messages.stream(**request) as stream:
            message = stream.get_final_message()
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"error {e.status_code} from the model service: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("network error reaching the model service") from e
    read = getattr(message.usage, "cache_read_input_tokens", 0) or 0
    written = getattr(message.usage, "cache_creation_input_tokens", 0) or 0
    return {"text": "".join(block.text for block in message.content if block.type == "text"), "stop": message.stop_reason,
            "usage": {"input": (message.usage.input_tokens or 0) + read + written, "output": message.usage.output_tokens or 0,
                      "read_from_cache": read}}
