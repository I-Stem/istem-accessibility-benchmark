"""The request formats ("adapters") the benchmark can speak. One file each.

A provider in models.yaml names the adapter it speaks; its address, its key and its limits are all written there, and a
model's request settings are passed through as they are. So an adapter knows a format, never a company or a model.

    anthropic_messages.py   "anthropic-messages"   the Anthropic Messages API
    openai_chat.py          "openai-chat"          the OpenAI chat format
    gemini.py               "gemini"               Google's generateContent format

TO ADD A REQUEST FORMAT
    1. Add a file here with one function, registered under the name models.yaml will use:

           from . import adapter, key, merge, post_json

           @adapter("my-format", owns=("model", "system", "messages", "max_tokens"))
           def send(provider, model, system, messages, options):
               ...

       owns       the parts of the request this format fills in itself; models.yaml may not set them under `request`

       provider   the provider's entry in models.yaml (address, name of the key, anything else written there)
       model      the model's entry in models.yaml: model["id"], model["max_tokens"], model["request"]
       system     the role text and the task's documents, as one string
       messages   the conversation so far: [{"role": "user" | "assistant", "content": "..."}], ending with a user message
       options    {"cache": whether text sent before may be read from a cache, "timeout": seconds to wait}

       It returns {"text": the reply, "stop": why the model stopped,
                   "usage": {"input": tokens read, "output": tokens written, "read_from_cache": tokens read from a cache}}.
       It raises RuntimeError when the service fails, so that the call is tried again.
       It sends the system text and the messages exactly as given, and merges model["request"] into the request as
       written. It adds no instruction of its own and falls back to no other model.
    2. Import the file at the bottom of this one.
    3. Use it: add a provider with `adapter: my-format` to models.yaml, and the provider's models.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

ADAPTERS: dict = {}      # name -> the function that sends a request in that format
OWNS: dict = {}          # name -> the parts of a request the format fills in itself


def adapter(name: str, owns: tuple = ()):
    """Register a request format under the name models.yaml uses for it. `owns` names the parts of a request the
    format fills in itself (the model, the conversation): a model's `request` in models.yaml may not set them, so
    that every model is sent the same words."""
    def register(send):
        ADAPTERS[name] = send
        OWNS[name] = tuple(owns)
        return send
    return register


def key(provider: dict, field: str = "api_key_env") -> str | None:
    """The value of the key (or other secret) whose name the provider's entry gives under `field`. None if it gives none."""
    name = provider.get(field)
    if not name:
        return None
    if not os.environ.get(name):
        raise SystemExit(f"{name} is not set. Put it in .env (see .env.example).")
    return os.environ[name]


def merge(base: dict, extra: dict | None) -> dict:
    """`extra` laid over `base`, going into nested settings, so a model's request can set one value inside a group."""
    out = dict(base)
    for name, value in (extra or {}).items():
        out[name] = merge(out[name], value) if isinstance(value, dict) and isinstance(out.get(name), dict) else value
    return out


def post_json(url: str, headers: dict, body: dict, timeout: float) -> dict:
    """Send one JSON request and return the JSON reply. Any failure is a RuntimeError that says what the service said."""
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"error {e.code} from the model service: {e.read().decode(errors='replace')[:300]}") from e
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:      # a dropped connection or a cut-off reply
        raise RuntimeError(f"network error reaching the model service: {e}") from e


from . import anthropic_messages, gemini, openai_chat  # noqa: E402,F401  each registers its format
