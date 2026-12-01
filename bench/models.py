"""One way to call every model, whichever service hosts it.

models.yaml says everything: the providers (which request format each speaks, its address, the name of its key) and the
models (which provider hosts each, and the request settings it is run with). This file reads it and makes the call.
It knows no company and no model by name. The request formats themselves are in bench/providers/.

    To add a model or a provider    edit models.yaml (the top of that file says how)
    To add a request format         add a file to bench/providers/ (the top of bench/providers/__init__.py says how)

A model under test is called with no fallback: if it declines, the decline is what gets scored.
"""

from __future__ import annotations

import csv
import datetime
import os
import threading
import time

import yaml

from .providers import ADAPTERS
from .tasks import BENCHMARK, ROOT, load_env

load_env()
CONFIG = yaml.safe_load((ROOT / "models.yaml").read_text())
PROVIDERS = {name: {**entry, "name": name} for name, entry in CONFIG["providers"].items()}   # the services that host models
MODELS = CONFIG["models"]            # every model that can be called
TESTED = CONFIG["tested"]            # the models a full run tests
USAGE_LOG = ROOT / "runs" / "usage-log.csv"
_log_lock = threading.Lock()


def provider_of(model: str) -> dict:
    """The provider's entry for a model, with a plain message if models.yaml does not hang together."""
    name = MODELS[model].get("provider")
    if name not in PROVIDERS:
        raise SystemExit(f"{model}: models.yaml gives the provider '{name}', which is not under providers. There: {', '.join(PROVIDERS)}")
    if PROVIDERS[name].get("adapter") not in ADAPTERS:
        raise SystemExit(f"provider {name}: models.yaml gives the adapter '{PROVIDERS[name].get('adapter')}', which bench/providers/ "
                         f"does not have. There: {', '.join(ADAPTERS)}")
    return PROVIDERS[name]


def settings_of(model: str) -> dict:
    """How a model is run: what is saved with every conversation, so a result can be traced to it."""
    spec = MODELS[model]
    return {"provider": spec.get("provider"), "id": spec.get("id"), "max_tokens": spec.get("max_tokens"), "request": spec.get("request") or {}}


def ready(model: str) -> str:
    """ "yes" if the model can be run as things stand, or what is in the way."""
    spec = MODELS[model]
    if spec.get("paused"):
        return "paused"
    provider = PROVIDERS.get(spec.get("provider"))
    if provider is None:
        return f"no provider '{spec.get('provider')}'"
    if provider.get("adapter") not in ADAPTERS:
        return f"no adapter '{provider.get('adapter')}'"
    optional = {"account_env"}                              # names a provider may give without their being needed
    missing = [name for field, name in provider.items() if field.endswith("_env") and field not in optional and not os.environ.get(name)]
    return "missing " + ", ".join(missing) if missing else "yes"


def is_blocked(model: str, text) -> bool:
    """Whether an error, or the reason a model stopped, means the provider's content filter refused."""
    signs = PROVIDERS.get(MODELS[model].get("provider"), {}).get("blocked_when") or []
    return any(str(sign).lower() in str(text or "").lower() for sign in signs)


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


def call(model: str, messages: list[dict], system: str | None = None, label: str = "", cache: bool = False, timeout: float | None = None) -> dict:
    """Send one request. Returns {"text", "stop", "usage", "seconds", "settings"}. A failed request is tried again."""
    spec, provider = MODELS[model], provider_of(model)
    run = BENCHMARK["run"]
    options = {"cache": cache, "timeout": provider.get("timeout_seconds") or timeout or run["timeout_seconds"]}
    send = ADAPTERS[provider["adapter"]]
    last_error = None
    for attempt in range(run["attempts"]):
        started = time.time()
        try:
            result = send(provider, spec, system, messages, options)
        except RuntimeError as e:
            last_error = e
            if is_blocked(model, e):                        # a refusal by the content filter will not change on a second try
                break
            time.sleep(run["seconds_between_attempts"] * (attempt + 1))
            continue
        result["seconds"] = round(time.time() - started, 1)
        result["settings"] = {**settings_of(model), **options}
        _log(label, model, result["usage"])
        return result
    raise RuntimeError(f"{model}: {last_error}")
