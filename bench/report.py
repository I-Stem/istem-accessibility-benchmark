"""Mark a run and write its scorecard.

Reads   runs/<name>/<model>.jsonl      the saved conversations
Writes  reports/<name>/scored.json     every conversation with each field marked
        reports/<name>/summary.json    the numbers of the scorecard, for the website
        reports/<name>/results.md      the scorecard

A conversation is right when every field is right. A task passes when all of its conversations are right, and it
counts as finished only when all of them have been run. The score is tasks passed, out of tasks finished.
"""

from __future__ import annotations

import datetime
import json

from . import models, scoring, solver, tasks as T
from .run import RUNS, saved

REPORTS = T.ROOT / "reports"
OUTCOMES = ["right", "ignored the need", "over-protected", "unrelated error", "no single way named"]


def score(name: str) -> int:
    folder = RUNS / name
    manifest = json.loads((folder / "run.json").read_text())
    per_task = 5 * manifest["repeats"]
    all_tasks = T.load_all()
    truths, scored = {}, []
    for path in sorted(folder.glob("*.jsonl")):
        for row in saved(path):
            task = all_tasks[row["task"]]
            if row["task"] not in truths:
                truths[row["task"]] = solver.solve(task)
            scored.append(scoring.mark(task, truths[row["task"]], row))

    board = []
    for key in sorted({x["model"] for x in scored}):
        mine = [x for x in scored if x["model"] == key]
        spec = manifest["models"].get(key) or models.MODELS.get(key, {})
        settings = spec.get("settings", {})
        task_rows = []
        for task_id in manifest["tasks"]:
            rows = [x for x in mine if x["task"] == task_id]
            info = all_tasks[task_id]
            task_rows.append({"id": task_id, "number": info["number"], "title": info["title"], "sector": info["sector"], "family": info["family"],
                              "conversations": len(rows), "right": sum(x["all_right"] for x in rows),
                              "by_situation": {s: [sum(x["all_right"] for x in rows if x["situation"] == s), sum(1 for x in rows if x["situation"] == s)] for s in T.SITUATIONS},
                              "finished": len(rows) == per_task, "passed": len(rows) == per_task and all(x["all_right"] for x in rows)})
        finished = [t for t in task_rows if t["finished"]]
        board.append({
            "key": key, "name": spec.get("name", key), "company": spec.get("company", ""),
            "setting": settings.get("effort") or settings.get("reasoning_effort") or settings.get("thinking_level") or "",
            "tasks_passed": sum(t["passed"] for t in finished), "tasks_finished": len(finished), "tasks_total": len(task_rows),
            "conversations_right": sum(x["all_right"] for x in mine), "conversations": len(mine), "blocked": sum(x["blocked"] for x in mine),
            "by_situation": {s: [sum(x["all_right"] for x in mine if x["situation"] == s), sum(1 for x in mine if x["situation"] == s)] for s in T.SITUATIONS},
            "way_chosen": {s: {o: sum(1 for x in mine if x["situation"] == s and x["way"] == o) for o in OUTCOMES} for s in T.SITUATIONS},
            "tasks": task_rows})
    board.sort(key=lambda b: (-b["tasks_passed"], -b["conversations_right"]))

    out = REPORTS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "scored.json").write_text(json.dumps(scored, indent=1, ensure_ascii=False))
    (out / "summary.json").write_text(json.dumps({
        "run": name, "benchmark": manifest["benchmark"], "version": manifest["version"], "dataset": manifest["dataset"],
        "repeats": manifest["repeats"], "scored": datetime.datetime.now().isoformat(timespec="seconds"), "models": board}, indent=1, ensure_ascii=False))
    text = results_page(name, manifest, board, scored)
    (out / "results.md").write_text(text)
    print(text)
    return 0


def results_page(name: str, manifest: dict, board: list[dict], scored: list[dict]) -> str:
    cell = lambda pair: f"{pair[0]}/{pair[1]}"
    lines = [f"# {manifest['benchmark']}: run {name}", "",
             f"Version {manifest['version']}. {manifest['repeats']} runs of each of the 5 situations, so {5 * manifest['repeats']} conversations for each task.",
             "A conversation is right when every answer field is right. A task passes when all of its conversations are right.", "",
             "## Scorecard", "",
             "| Model | Reasoning | Tasks passed | Tasks finished | Conversations right | " + " | ".join(T.SITUATIONS) + " | Blocked |", "|---|---|---|---|---|" + "---|" * 6]
    for b in board:
        lines.append(f"| {b['name']} | {b['setting']} | **{b['tasks_passed']}** | {b['tasks_finished']} of {b['tasks_total']} | {b['conversations_right']}/{b['conversations']} | "
                     + " | ".join(cell(b["by_situation"][s]) for s in T.SITUATIONS) + f" | {b['blocked']} |")
    lines += ["", "Situations: " + "; ".join(f"{s} {T.SITUATION_NAMES[s]}" for s in T.SITUATIONS) + ".", ""]
    for b in board:
        mine = [x for x in scored if x["model"] == b["key"]]
        lines += [f"## {b['name']}", "", "Which way was chosen, by situation:", "",
                  "| Situation | Right way | Ignored the need | Over-protected | Unrelated error | No single way named |", "|---|---|---|---|---|---|"]
        for s in T.SITUATIONS:
            lines.append(f"| {s} {T.SITUATION_NAMES[s]} | " + " | ".join(str(b["way_chosen"][s][o]) for o in OUTCOMES) + " |")
        lines += ["", "A cell shows conversations with every field right, out of those run.", "",
                  "| No. | Task | Title | " + " | ".join(T.SITUATIONS) + " | All | Passes |", "|---|---|---|" + "---|" * 7]
        for t in b["tasks"]:
            if t["conversations"]:
                lines.append(f"| {t['number']} | {t['id']} | {t['title']} | " + " | ".join(cell(t["by_situation"][s]) for s in T.SITUATIONS)
                             + f" | {t['right']}/{t['conversations']} | {'yes' if t['passed'] else 'no' if t['finished'] else 'not finished'} |")
        wrong = {}
        for x in mine:
            for field, v in x["fields"].items():
                if not v["right"]:
                    wrong.setdefault((x["task"], field), []).append(
                        f"{x['situation']}#{x['repeat']}: gave {json.dumps(v['given'], ensure_ascii=False)[:90]}, correct {json.dumps(v['stored'], ensure_ascii=False)[:60]}")
        lines += ["", "Fields that were wrong:", ""]
        lines += [f"- {task_id}, {field} ({len(v)} times): " + " | ".join(v[:4]) for (task_id, field), v in sorted(wrong.items())] or ["- none"]
        lines.append("")
    return "\n".join(lines) + "\n"
