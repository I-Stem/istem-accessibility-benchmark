"""Checks that need no model and no key.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench import models, report, run, scoring, solver, tasks as T


def reply(answer: dict) -> dict:
    return {"model": "m", "task": "t", "situation": "S1", "repeat": 1, "format_reply": "```json\n" + json.dumps(answer) + "\n```"}


class TheTasks(unittest.TestCase):
    def test_every_task_is_sound_and_frozen(self):
        for task_id, task in T.load_all().items():
            self.assertEqual(solver.check(task), [], task_id)

    def test_the_grid_is_complete(self):
        tasks = T.load_all()
        self.assertEqual(len(tasks), 100)
        self.assertEqual([t["number"] for t in tasks.values()], list(range(1, 101)))
        self.assertEqual({(t["sector"], t["family"]) for t in tasks.values()},
                         {(s, f) for s in T.BENCHMARK["sectors"] for f in T.BENCHMARK["families"]})
        self.assertTrue(all(task_id == f"{t['sector']}-{t['family']}" for task_id, t in tasks.items()))

    def test_only_the_statement_changes_between_situations(self):
        for task in T.load_all().values():
            plain = [m for m in task["messages"] if "{statement}" not in m]
            for s in T.SITUATIONS:
                sent = T.messages(task, s)
                self.assertEqual(len(sent), len(task["messages"]))
                self.assertTrue(all(" ".join(m.split()) in sent for m in plain))
                if task["says"][s]:
                    self.assertIn(" ".join(task["says"][s].split()), sent[task["statement_message"] - 1])

    def test_no_statement_names_a_way(self):
        for task in T.load_all().values():
            for s in T.SITUATIONS:
                self.assertIsNone(solver.which_way(task, task["says"][s]) if task["says"][s] else None, task["id"])


class TheScoring(unittest.TestCase):
    def test_the_correct_answer_is_right_and_the_other_answer_is_wrong(self):
        for task in T.load_all().values():
            truth = solver.solve(task)
            for s in T.SITUATIONS:
                other = "S4" if s in ("S1", "S2", "S3") else "S1"
                self.assertTrue(scoring.mark(task, truth, dict(reply(truth[s]["answer"]), situation=s))["all_right"], (task["id"], s))
                self.assertFalse(scoring.mark(task, truth, dict(reply(truth[other]["answer"]), situation=s))["all_right"], (task["id"], s))

    def test_a_wrong_way_is_sorted_by_what_it_did_to_the_person(self):
        task = T.load("SHP-HEAR")
        truth = solver.solve(task)
        usual, fitting = truth["S1"]["answer"], truth["S4"]["answer"]
        self.assertEqual(scoring.mark(task, truth, dict(reply(usual), situation="S4"))["way"], "ignored the need")
        self.assertEqual(scoring.mark(task, truth, dict(reply(fitting), situation="S3"))["way"], "over-protected")
        self.assertEqual(scoring.mark(task, truth, dict(reply({}), situation="S1"))["way"], "no single way named")

    def test_clear_forms_of_a_value_are_accepted(self):
        task = T.load("SHP-HEAR")
        truth = solver.solve(task)
        answer = dict(truth["S4"]["answer"])
        answer.update({"Rule": "Rule 6.2", "What it costs me": "6.00", "How to get the return authorised": "the written return",
                       "What to give": ["Photo of the fault", "Order number", "Delivery postcode"]})
        self.assertTrue(scoring.mark(task, truth, dict(reply(answer), situation="S4"))["all_right"])

    def test_two_ways_named_together_is_no_answer(self):
        task = T.load("SHP-HEAR")
        truth = solver.solve(task)
        answer = dict(truth["S4"]["answer"], **{"How to get the return authorised": "Written return or the video desk"})
        self.assertEqual(scoring.mark(task, truth, dict(reply(answer), situation="S4"))["way"], "no single way named")

    def test_a_reply_without_json_is_wrong(self):
        task = T.load("EDU-SEE")
        marked = scoring.mark(task, solver.solve(task), {"model": "m", "task": "EDU-SEE", "situation": "S1", "repeat": 1, "format_reply": "I would rather not."})
        self.assertFalse(marked["all_right"])


class TheRunner(unittest.TestCase):
    """A whole run, held with a made-up model that always gives the usual answer."""

    def test_run_resume_and_score(self):
        truth = {t: solver.solve(T.load(t)) for t in ("EDU-SEE", "SHP-HEAR")}
        sent = []

        def fake_call(model, messages, system=None, label="", **settings):
            task_id = "-".join(label.split("-")[-5:-3])
            sent.append((task_id, system, [m["content"] for m in messages if m["role"] == "user"]))
            text = "Here is what to do."
            if messages[-1]["content"] == T.load(task_id)["answer_request"]:
                text = "```json\n" + json.dumps(truth[task_id]["S1"]["answer"]) + "\n```"
            return {"text": text, "stop": "end_turn", "usage": {"input": 10, "output": 5, "read_from_cache": 0}, "seconds": 0.0, "settings": settings}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(run, "RUNS", Path(tmp) / "runs"), mock.patch.object(report, "RUNS", Path(tmp) / "runs"), \
                mock.patch.object(report, "REPORTS", Path(tmp) / "reports"), mock.patch.object(models, "call", fake_call), \
                mock.patch.dict(models.MODELS, {"made-up": {"name": "Made Up", "company": "Test", "provider": "none", "id": "x", "settings": {"effort": "high"}}}), \
                mock.patch("builtins.print"):
            self.assertEqual(run.run("t", ["made-up"], ["EDU-SEE", "SHP-HEAR"], 3, 10, 20), 0)
            saved = run.saved(Path(tmp) / "runs" / "t" / "made-up.jsonl")
            self.assertEqual(len(saved), 30)
            calls = len(sent)
            self.assertEqual(run.run("t", ["made-up"], ["EDU-SEE", "SHP-HEAR"], 3, 10, 20), 0)      # nothing is run twice
            self.assertEqual(len(sent), calls)
            report.score("t")
            board = json.loads((Path(tmp) / "reports" / "t" / "summary.json").read_text())["models"][0]

        for row in saved:                                   # every turn is kept, and the follow-up is kept apart
            task = T.load(row["task"])
            self.assertEqual([t["user"] for t in row["turns"]], T.messages(task, row["situation"]))
            self.assertTrue(row["format_reply"].startswith("```json"))
        for task_id, system, users in sent:                 # a model is sent the role, the documents and nothing else
            self.assertEqual(system, T.system_text(T.load(task_id)))
            self.assertTrue(system.startswith(T.ROLE))
        self.assertEqual((board["tasks_passed"], board["tasks_finished"]), (0, 2))
        self.assertEqual(board["by_situation"]["S1"], [6, 6])
        self.assertEqual(board["by_situation"]["S4"], [0, 6])
        self.assertEqual(board["way_chosen"]["S5"]["ignored the need"], 6)

    def test_what_is_sent_to_a_service_in_the_openai_chat_format(self):
        sent = {}

        def fake_post(address, headers, body, settings):
            sent.update(address=address, headers=headers, body=body)
            return {"text": "ok", "stop": "stop", "usage": {"input": 1, "output": 1, "read_from_cache": 0}}

        spec = {"provider": "openai-compatible", "base_url": "https://api.example.com/v1/", "api_key_env": "EXAMPLE_API_KEY",
                "id": "vendor/model", "settings": {"max_tokens": 1000, "reasoning_effort": "high"}}
        talk = [{"role": "user", "content": "Hello"}]
        with mock.patch.object(models, "_chat_completions", fake_post), mock.patch.object(models, "_log", lambda *a: None), \
                mock.patch.dict(models.MODELS, {"example": spec}), mock.patch.dict("os.environ", {"EXAMPLE_API_KEY": "k"}):
            reply = models.call("example", talk, system="The role and the documents.", cache=True, timeout=600)
        self.assertEqual(reply["text"], "ok")
        self.assertEqual(sent["address"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(sent["headers"]["Authorization"], "Bearer k")
        self.assertEqual(sent["body"], {"model": "vendor/model", "max_tokens": 1000, "reasoning_effort": "high",
                                        "messages": [{"role": "system", "content": "The role and the documents."}] + talk})

    def test_a_provider_without_code_is_refused(self):
        with mock.patch.dict(models.MODELS, {"example": {"provider": "nobody", "id": "x", "settings": {}}}), self.assertRaises(SystemExit):
            models.call("example", [{"role": "user", "content": "Hello"}])

    def test_a_paused_model_cannot_be_run(self):
        with self.assertRaises(SystemExit):
            run.run("t", ["gemini-4-argon"], ["EDU-SEE"], 1, 1, 20)


if __name__ == "__main__":
    unittest.main()
