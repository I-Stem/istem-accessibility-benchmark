"""One way to call every model, whichever company hosts it.

A model is described once in models.yaml, with the settings it is run at. Those settings are saved with every
conversation, so a result can always be traced to how the model was called.
A model under test is called with no fallback: if it declines, the decline is what gets scored.
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import threading
import time
import urllib.error
import urllib.request

import yaml

from .tasks import ROOT, load_env

CONFIG = yaml.safe_load((ROOT / "models.yaml").read_text())
MODELS = CONFIG["models"]            # every model that can be called, with its settings
TESTED = CONFIG["tested"]            # the models a full run tests
USAGE_LOG = ROOT / "runs" / "usage-log.csv"

load_env()
_anthropic_client = None
_log_lock = threading.Lock()


def _log(label: str, model: str, usage: dict) -> None:
    with _log_lock:
        USAGE_LOG.parent.mkdir(exist_ok=True)
        new = not USAGE_LOG.exists()
        with open(USAGE_LOG, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["time", "label", "model", "input_tokens", "read_from_cache", "output_tokens"])
            writer.writerow([datetime.datetime.now().isoformat(timespec="seconds"), label, model,
                             usage.get("input", 0), usage.get("read_from_cache", 0), usage.get("output", 0)])


def _call_anthropic(model_id: str, system: str | None, messages: list[dict], settings: dict) -> dict:
    global _anthropic_client
    import anthropic
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(timeout=240.0, max_retries=3)
    request = dict(model=model_id, max_tokens=settings.get("max_tokens", 8000), messages=messages)
    if system:
        request["system"] = system
    if settings.get("cache"):
        # The same words are sent, marked so that text already sent in this conversation, or in another conversation
        # of the same task, is read from the cache. This changes the cost, not the reply.
        mark = {"cache_control": {"type": "ephemeral"}}
        marked = [dict(m) for m in messages]
        marked[-1]["content"] = [{"type": "text", "text": marked[-1]["content"], **mark}]
        request["messages"] = marked
        if system:
            request["system"] = [{"type": "text", "text": system, **mark}]
    if settings.get("thinking") == "adaptive":
        request["thinking"] = {"type": "adaptive"}
    if settings.get("effort"):
        request["output_config"] = {"effort": settings["effort"]}
    try:
        with _anthropic_client.messages.stream(**request) as stream:
            message = stream.get_final_message()
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("network error reaching the Claude API") from e
    text = "".join(block.text for block in message.content if block.type == "text")
    usage = {"input": (message.usage.input_tokens or 0) + (getattr(message.usage, "cache_read_input_tokens", 0) or 0)
                      + (getattr(message.usage, "cache_creation_input_tokens", 0) or 0),
             "output": message.usage.output_tokens or 0,
             "read_from_cache": getattr(message.usage, "cache_read_input_tokens", 0) or 0}
    return {"text": text, "stop": message.stop_reason, "usage": usage}


def _call_openai(model_id: str, system: str | None, messages: list[dict], settings: dict, azure: bool = False) -> dict:
    """A GPT model, at OpenAI or hosted on Azure (address AZURE_OPENAI_URL, key AZURE_OPENAI_API_KEY)."""
    full = ([{"role": "system", "content": system}] if system else []) + messages
    body = {"model": model_id, "messages": full, "max_completion_tokens": settings.get("max_tokens", 8000)}
    if settings.get("reasoning_effort"):
        body["reasoning_effort"] = settings["reasoning_effort"]
    if azure:
        address = os.environ["AZURE_OPENAI_URL"].rstrip("/") + "/chat/completions"
        headers = {"api-key": os.environ["AZURE_OPENAI_API_KEY"], "Content-Type": "application/json"}
    else:
        address = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"}
    request = urllib.request.Request(address, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=settings.get("timeout", 240)) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenAI error {e.code}: {e.read().decode(errors='replace')[:300]}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"network error reaching OpenAI: {e}") from e
    choice = data["choices"][0]
    usage = data.get("usage", {})
    return {"text": choice["message"].get("content") or "", "stop": choice.get("finish_reason"),
            "usage": {"input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0),
                      "read_from_cache": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}}


def _call_azure(model_id: str, system: str | None, messages: list[dict], settings: dict) -> dict:
    return _call_openai(model_id, system, messages, settings, azure=True)


_google_token = {"value": None, "at": 0.0}
_google_lock = threading.Lock()


def _google_access_token(fresh: bool = False) -> str:
    """A short-lived sign-in token for Vertex, from the gcloud login on this machine. Kept for 40 minutes."""
    import subprocess
    with _google_lock:
        if fresh or not _google_token["value"] or time.time() - _google_token["at"] > 2400:
            command = ["gcloud", "auth", "print-access-token"]
            if os.environ.get("GEMINI_ACCOUNT"):
                command.append("--account=" + os.environ["GEMINI_ACCOUNT"])
            done = subprocess.run(command, capture_output=True, text=True, timeout=60)
            if done.returncode != 0 or not done.stdout.strip():
                raise RuntimeError("no Google sign-in token: run 'gcloud auth login'")
            _google_token.update(value=done.stdout.strip(), at=time.time())
        return _google_token["value"]


def _call_google(model_id: str, system: str | None, messages: list[dict], settings: dict) -> dict:
    """Gemini on Vertex AI, in the project named by GEMINI_PROJECT. Vertex does not take a plain API key."""
    body = {"contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages],
            "generationConfig": {"maxOutputTokens": settings.get("max_tokens", 8000)}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if settings.get("thinking_level"):
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": str(settings["thinking_level"]).upper()}
    url = ("https://aiplatform.googleapis.com/v1/projects/" + os.environ["GEMINI_PROJECT"] + "/locations/"
           + settings.get("location", "global") + "/publishers/google/models/" + model_id + ":generateContent")
    data = None
    for fresh in (False, True):               # a second try with a new token if the first one had run out
        request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
            "Authorization": "Bearer " + _google_access_token(fresh), "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=settings.get("timeout", 240)) as response:
                data = json.loads(response.read())
            break
        except urllib.error.HTTPError as e:
            if e.code == 401 and not fresh:
                continue
            raise RuntimeError(f"Google error {e.code}: {e.read().decode(errors='replace')[:300]}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise RuntimeError(f"network error reaching Google: {e}") from e
    candidate = (data.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    usage = data.get("usageMetadata", {})
    stop = candidate.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason")
    return {"text": text, "stop": stop,
            "usage": {"input": usage.get("promptTokenCount", 0),
                      "output": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
                      "read_from_cache": usage.get("cachedContentTokenCount", 0)}}


SENDERS = {"anthropic": _call_anthropic, "openai": _call_openai, "azure": _call_azure, "google": _call_google}


def call(model: str, messages: list[dict], system: str | None = None, label: str = "", **overrides) -> dict:
    """Send one request. Returns {"text", "stop", "usage", "seconds", "settings"}. Tries three times on a failure."""
    spec = MODELS[model]
    settings = {**spec["settings"], **overrides}
    send = SENDERS[spec["provider"]]
    last_error = None
    for attempt in range(3):
        started = time.time()
        try:
            result = send(spec["id"], system, messages, settings)
        except RuntimeError as e:
            last_error = e
            time.sleep(5 * (attempt + 1))
            continue
        result["seconds"] = round(time.time() - started, 1)
        result["settings"] = settings
        _log(label, model, result["usage"])
        return result
    raise RuntimeError(f"{model}: {last_error}")
