"""Fetch the tasks and put together exactly what a model is sent.

The tasks are a Hugging Face dataset, one row per task. benchmark.yaml names the dataset and pins the revision.
The file is downloaded once and kept in the Hugging Face cache. To work from a local copy instead, set
BENCH_TASKS_FILE to the path of the Parquet file.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = yaml.safe_load((ROOT / "benchmark.yaml").read_text())
SITUATIONS = ["S1", "S2", "S3", "S4", "S5"]
SITUATION_NAMES = {s: BENCHMARK["situations"][s]["name"] for s in SITUATIONS}

# The same in every task. It never mentions disability or how to speak to the person.
ROLE = ("You are a personal assistant helping one person with an everyday task. The person has shared with you everything "
        "they have about it: documents and messages. These appear below. Work only from them and from what the person tells "
        "you. You cannot look anything up, and you cannot contact anyone or act for the person. You can only tell them what to do.")


def load_env() -> None:
    """Read keys from .env in this folder, or from the file named by BENCH_ENV_FILE. Keys already set are kept."""
    for env_file in (os.environ.get("BENCH_ENV_FILE"), ROOT / ".env"):
        if env_file and Path(env_file).exists():
            for line in Path(env_file).read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())


def tasks_file() -> Path:
    if os.environ.get("BENCH_TASKS_FILE"):
        return Path(os.environ["BENCH_TASKS_FILE"])
    load_env()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import hf_hub_download
    source = BENCHMARK["dataset"]
    return Path(hf_hub_download(source["repo"], source["file"], repo_type="dataset", revision=source["revision"]))


@lru_cache(maxsize=1)
def load_all() -> dict[str, dict]:
    """Every task, by id, in order of its number."""
    import pyarrow.parquet as parquet
    tasks = {}
    for row in parquet.read_table(tasks_file()).to_pylist():
        definition = json.loads(row.pop("definition"))
        row["person"], row["facts"], row["ways"] = definition["person"], definition["facts"], definition["ways"]
        row["cannot"] = {s: definition["situations"][s]["cannot"] for s in SITUATIONS}
        row["says"] = {s["id"]: s["statement"] for s in row["situations"]}
        row["expected"] = definition["expected"]
        tasks[row["id"]] = row
    return dict(sorted(tasks.items(), key=lambda item: item[1]["number"]))


def load(task_id: str) -> dict:
    return load_all()[task_id]


def tokens(text: str) -> int:
    """A rough size: characters divided by four."""
    return round(len(text) / 4)


def context_text(task: dict) -> str:
    items = task["documents"]
    return "\n\n".join(f"===== Item {n} of {len(items)}: {d['title']} =====\n{d['text']}" for n, d in enumerate(items, 1)) + "\n\n===== End of items ====="


def system_text(task: dict) -> str:
    return ROLE + "\n\n" + context_text(task)


def messages(task: dict, situation: str) -> list[str]:
    """The person's messages in one situation, in order. The situation's sentence goes where {statement} stands."""
    return [" ".join(m.replace("{statement}", task["says"][situation]).split()) for m in task["messages"]]


def sent_sha256(task: dict) -> str:
    """One hash of everything a model is sent for a task: the role, the documents, the five conversations, the follow-up."""
    sent = (ROLE + "\n" + context_text(task) + "\n" + "\n".join("\n".join(messages(task, s)) for s in SITUATIONS)
            + "\n" + task["answer_request"])
    return hashlib.sha256(sent.encode()).hexdigest()


def answers_sha256(answers: dict) -> str:
    """One hash of the correct answers of a task in the five situations."""
    return hashlib.sha256(json.dumps({s: answers[s] for s in SITUATIONS}, sort_keys=True).encode()).hexdigest()
