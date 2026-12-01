"""Hold the conversations with the tested models, and save every turn.

One conversation: the model is given the role and the documents, then the person's messages one at a time, each
answered before the next is sent. After the last answer, one more message asks for the answer already given, set out
in the task's fields. Nothing else is sent. Every task is run in all five situations, `repeats` times.

Each model runs on its own, with `parallel` conversations at a time, and writes its own files in runs/<name>/:

    <model>.jsonl          every finished conversation in full, one per line (kept; a conversation there is not run again)
    <model>.status.json    how far the model has got, rewritten after every conversation
    <model>.errors.log     conversations that failed, with the error

A conversation that fails is not saved, so the same command runs it again. A model that fails `stop_after`
conversations in a row is stopped, and the others carry on. A conversation the provider's content filter refuses is
saved, marked as blocked, and counts as wrong (models.yaml says, for each provider, how such a refusal is recognised).
"""

from __future__ import annotations

import datetime
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from . import models, tasks as T

RUNS = T.ROOT / "runs"


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def saved(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def converse(model: str, task: dict, situation: str, label: str, first_turn_done=None) -> dict:
    """One whole conversation. Returns its turns, the answer, the reply to the follow-up, and what it used."""
    system = T.system_text(task)
    messages, turns, used, seconds, reply = [], [], {"input": 0, "output": 0, "read_from_cache": 0}, 0.0, None
    out = {"turns": turns, "usage": used}
    try:
        for n, text in enumerate(T.messages(task, situation) + [task["answer_request"]]):
            messages.append({"role": "user", "content": text})
            reply = models.call(model, messages, system=system, label=f"{label}-turn{n + 1}", cache=T.BENCHMARK["run"]["prompt_cache"])
            if n == 0 and first_turn_done:
                first_turn_done()
            messages.append({"role": "assistant", "content": reply["text"].strip() or "(no reply)"})
            turns.append({"user": text, "assistant": reply["text"], "stop": reply["stop"]})
            for key in used:
                used[key] += reply["usage"].get(key, 0)
            seconds += reply["seconds"]
    except RuntimeError as e:
        if not models.is_blocked(model, e):
            raise
        out.update(blocked=True, error=str(e)[:400])       # the provider's filter refused this conversation
    finally:
        if first_turn_done:
            first_turn_done()
    finished = len(turns) == len(task["messages"]) + 1
    out.update(answer=turns[-2]["assistant"] if finished else "", format_reply=turns[-1]["assistant"] if finished else "",
               seconds=round(seconds, 1), settings=reply["settings"] if reply else models.settings_of(model))
    if finished:
        out["turns"] = turns[:-1]
    if any(models.is_blocked(model, t["stop"]) for t in turns):
        out["blocked"] = True
    return out


def run_model(name: str, model: str, task_ids: list[str], repeats: int, parallel: int, stop_after: int) -> dict:
    """Every conversation of one model that is not saved yet. Returns the model's final status."""
    folder = RUNS / name
    replies, status_file, errors = folder / f"{model}.jsonl", folder / f"{model}.status.json", folder / f"{model}.errors.log"
    earlier = saved(replies)
    done = {(r["task"], r["situation"], r["repeat"]) for r in earlier}
    # every task at once: the first round holds one conversation of each task, which also puts each task's
    # documents in the cache for the conversations of that task that follow
    jobs = [(t, s, r) for r in range(1, repeats + 1) for s in T.SITUATIONS for t in task_ids if (t, s, r) not in done]
    status = {"model": model, "state": "running", "total": len(task_ids) * repeats * 5, "done": len(done), "failed": 0,
              "blocked": sum(bool(r.get("blocked")) for r in earlier), "failed_in_a_row": 0,
              "input_tokens": sum(r["usage"]["input"] for r in earlier), "read_from_cache": sum(r["usage"]["read_from_cache"] for r in earlier),
              "output_tokens": sum(r["usage"]["output"] for r in earlier), "started": now(), "updated": now(), "note": ""}
    lock, stop = threading.Lock(), threading.Event()
    warmed: dict[str, threading.Event] = {}

    def write_status():
        status["updated"] = now()
        status_file.write_text(json.dumps(status, indent=1))

    def one(job):
        task_id, situation, repeat = job
        if stop.is_set():
            return
        with lock:                                         # the first conversation of a task goes ahead alone for one
            leads = task_id not in warmed                  # turn, so the documents are in the cache for the others
            gate = warmed.setdefault(task_id, threading.Event())
        if not leads:
            gate.wait(timeout=900)
        row = {"model": model, "task": task_id, "situation": situation, "repeat": repeat}
        try:
            row.update(converse(model, T.load(task_id), situation, f"{name}-{task_id}-{situation}-{repeat}", gate.set if leads else None))
        except Exception as e:  # noqa: BLE001  a failed conversation is reported and can be run again
            gate.set()
            with lock:
                status["failed"] += 1
                status["failed_in_a_row"] += 1
                with open(errors, "a") as f:
                    f.write(f"{now()} {task_id} {situation} #{repeat}: {type(e).__name__}: {str(e)[:500]}\n")
                print(f"[{model}] FAILED {task_id} {situation} #{repeat}: {str(e)[:160]}", flush=True)
                if status["failed_in_a_row"] >= stop_after and not stop.is_set():
                    stop.set()
                    status.update(state="stopped", note=f"stopped after {stop_after} failed conversations in a row; last error: {str(e)[:200]}")
                    print(f"[{model}] STOPPED after {stop_after} failed conversations in a row", flush=True)
                write_status()
            return
        row["time"] = now()
        with lock:
            with open(replies, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            status["done"] += 1
            status["failed_in_a_row"] = 0
            status["blocked"] += bool(row.get("blocked"))
            status["input_tokens"] += row["usage"]["input"]
            status["read_from_cache"] += row["usage"]["read_from_cache"]
            status["output_tokens"] += row["usage"]["output"]
            write_status()
            print(f"[{model}] {status['done']}/{status['total']}  {task_id} {situation} #{repeat}"
                  + ("  BLOCKED by the content filter" if row.get("blocked") else "")
                  + f"  {row['usage']['input']:,} in ({row['usage']['read_from_cache']:,} cached), {row['usage']['output']:,} out, {row['seconds']}s", flush=True)

    write_status()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(one, jobs))
    if status["state"] == "running":
        left = status["total"] - status["done"]
        status.update(state="finished" if not left else "incomplete",
                      note="" if not left else f"{left} conversations failed; run the same command again to retry them")
    write_status()
    print(f"[{model}] {status['state']}: {status['done']}/{status['total']} conversations saved. {status['note']}", flush=True)
    return status


def run(name: str, model_keys: list[str], task_ids: list[str], repeats: int, parallel: int, stop_after: int) -> int:
    for model in model_keys:
        if model not in models.MODELS:
            raise SystemExit(f"{model} is not in models.yaml")
        models.provider_of(model)                           # stops here, with the reason, if models.yaml does not hang together
        if models.ready(model) != "yes":
            raise SystemExit(f"{model} cannot be run: {models.ready(model)}")
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest_file = folder / "run.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {
        "name": name, "benchmark": T.BENCHMARK["name"], "version": T.BENCHMARK["version"], "dataset": T.BENCHMARK["dataset"],
        "repeats": repeats, "tasks": task_ids, "models": {}, "started": []}
    if manifest["repeats"] != repeats or manifest["tasks"] != task_ids:
        raise SystemExit(f"run {name} was started with other tasks or repeats; give it a new name or the same ones")
    manifest["models"].update({m: models.MODELS[m] for m in model_keys})
    manifest.setdefault("providers", {}).update({models.MODELS[m]["provider"]: models.provider_of(m) for m in model_keys})
    manifest["started"].append(now())
    manifest_file.write_text(json.dumps(manifest, indent=1))
    print(f"run {name}: {len(model_keys)} models, {len(task_ids)} tasks, {repeats} runs of each of 5 situations, {parallel} conversations at a time for each model", flush=True)
    results = {}
    threads = [threading.Thread(target=lambda m=m: results.update({m: run_model(name, m, task_ids, repeats, parallel, stop_after)})) for m in model_keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0 if all(results.get(m, {}).get("state") == "finished" for m in model_keys) else 1


def status(name: str) -> int:
    """Print how far each model of a run has got."""
    folder = RUNS / name
    files = sorted(folder.glob("*.status.json"))
    if not files:
        print(f"no run named {name}")
        return 1
    print("| Model | State | Conversations | Failed | Blocked | Input tokens | From cache | Output tokens | Last update |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in files:
        s = json.loads(path.read_text())
        quiet = (datetime.datetime.now() - datetime.datetime.fromisoformat(s["updated"])).total_seconds() / 60
        state = s["state"] + (f" (silent {quiet:.0f} min)" if s["state"] == "running" and quiet > 20 else "")
        print(f"| {s['model']} | {state} | {s['done']}/{s['total']} | {s['failed']} | {s['blocked']} | {s['input_tokens']:,} | "
              f"{s['read_from_cache']:,} | {s['output_tokens']:,} | {s['updated'][11:]} |")
        if s["note"]:
            print(f"|  | {s['note']} | | | | | | | |")
    return 0
