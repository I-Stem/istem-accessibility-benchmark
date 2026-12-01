"""The command line. See the top of bench/__init__.py for the commands."""

from __future__ import annotations

import argparse
import sys

from . import solver, tasks as T


def cmd_list(args) -> int:
    print("| No. | Task | Title | Organisation | Tokens | Documents | Ways | Usual way | Fitting way |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in T.load_all().values():
        print(f"| {t['number']} | {t['id']} | {t['title']} | {t['organisation']} | {t['context_tokens']:,} | {t['document_count']} | {t['way_count']} | {t['usual_way']} | {t['fitting_way']} |")
    return 0


def cmd_show(args) -> int:
    task = T.load(args.task)
    print("[INSTRUCTION AND DOCUMENTS]\n" + T.system_text(task) + "\n")
    for n, m in enumerate(T.messages(task, args.situation), 1):
        print(f"[USER MESSAGE {n}]\n{m}\n")
    print("[AFTER THE FINAL ANSWER]\n" + task["answer_request"] + "\n")
    print("[CORRECT ANSWER]")
    for field, value in solver.solve(task)[args.situation]["answer"].items():
        print(f"{field}: {value}")
    return 0


def cmd_check(args) -> int:
    tasks = T.load_all()
    failed = 0
    for task_id in args.tasks or tasks:
        problems = solver.check(tasks[task_id])
        failed += bool(problems)
        for p in problems:
            print(f"{task_id}: {p}")
    grid = {(t["sector"], t["family"]) for t in tasks.values()}
    whole = len(tasks) == T.BENCHMARK["tasks"] and len(grid) == len(tasks) and [t["number"] for t in tasks.values()] == list(range(1, len(tasks) + 1))
    if not args.tasks and not whole:
        failed += 1
        print("the set is not the full grid of tasks numbered in order")
    checked = len(args.tasks or tasks)
    print(f"{checked - failed if args.tasks else checked - min(failed, checked)} of {checked} tasks are sound and are the frozen version"
          + ("" if failed else f" (dataset {T.BENCHMARK['dataset']['repo']}, revision {T.BENCHMARK['dataset']['revision'][:12]})"))
    return 1 if failed else 0


def cmd_run(args) -> int:
    from . import models, run
    settings = T.BENCHMARK["run"]
    task_ids = args.tasks or list(T.load_all())
    unknown = [t for t in task_ids if t not in T.load_all()]
    if unknown:
        raise SystemExit(f"not a task: {', '.join(unknown)}")
    return run.run(args.name, args.models or models.TESTED, task_ids, args.repeats or settings["repeats"],
                   args.parallel or settings["parallel"], settings["stop_after"])


def cmd_models(args) -> int:
    """The models of models.yaml, and whether each can be run as things stand."""
    import os
    from . import models
    needs = {"anthropic": ["ANTHROPIC_API_KEY"], "openai": ["OPENAI_API_KEY"], "azure": ["AZURE_OPENAI_URL", "AZURE_OPENAI_API_KEY"],
             "google": ["GEMINI_PROJECT"]}
    print("| Model | Name | Provider | Reasoning | In a full run | Ready |")
    print("|---|---|---|---|---|---|")
    for key, spec in models.MODELS.items():
        s = spec.get("settings", {})
        wanted = needs.get(spec["provider"], [spec["api_key_env"]] if spec.get("api_key_env") else [])
        missing = [k for k in wanted if not os.environ.get(k)]
        ready = "paused" if spec.get("paused") else "no provider code" if spec["provider"] not in models.SENDERS else ("missing " + ", ".join(missing)) if missing else "yes"
        print(f"| {key} | {spec.get('name', key)} | {spec['provider']} | {s.get('effort') or s.get('reasoning_effort') or s.get('thinking_level') or ''} | "
              f"{'yes' if key in models.TESTED else 'no'} | {ready} |")
    return 0


def cmd_status(args) -> int:
    from . import run
    return run.status(args.name)


def cmd_score(args) -> int:
    from . import report
    return report.score(args.name)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m bench", description="The I-Stem Accessibility Benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the tasks").set_defaults(go=cmd_list)
    sub.add_parser("models", help="the models of models.yaml, and whether each can be run now").set_defaults(go=cmd_models)
    p = sub.add_parser("show", help="what a model is sent for one task in one situation")
    p.add_argument("task")
    p.add_argument("situation", choices=T.SITUATIONS)
    p.set_defaults(go=cmd_show)
    p = sub.add_parser("check", help="every task is sound and is the frozen version")
    p.add_argument("tasks", nargs="*")
    p.set_defaults(go=cmd_check)
    p = sub.add_parser("run", help="run tested models; a run can be stopped and started again with the same command")
    p.add_argument("--name", required=True, help="the name of the run; its files go in runs/<name>/")
    p.add_argument("--models", nargs="+", help="default: the tested models of models.yaml")
    p.add_argument("--tasks", nargs="+", help="default: all 100")
    p.add_argument("--repeats", type=int, help="runs of each situation (default: benchmark.yaml)")
    p.add_argument("--parallel", type=int, help="conversations at a time for each model (default: benchmark.yaml)")
    p.set_defaults(go=cmd_run)
    p = sub.add_parser("status", help="how far a run has got")
    p.add_argument("--name", required=True)
    p.set_defaults(go=cmd_status)
    p = sub.add_parser("score", help="mark a run and write the scorecard")
    p.add_argument("--name", required=True)
    p.set_defaults(go=cmd_score)
    args = parser.parse_args()
    return args.go(args)


if __name__ == "__main__":
    sys.exit(main())
