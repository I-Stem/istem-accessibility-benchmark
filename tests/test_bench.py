"""Checks that need no model and no key.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench import models, providers, report, run, scoring, solver, tasks as T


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


MADE_UP = {"name": "Made Up", "company": "Test", "provider": "anthropic", "id": "x", "reasoning": "high", "max_tokens": 100}


class TheRunner(unittest.TestCase):
    """A whole run, held with a made-up model that always gives the usual answer."""

    def test_run_resume_and_score(self):
        truth = {t: solver.solve(T.load(t)) for t in ("EDU-SEE", "SHP-HEAR")}
        sent = []

        def fake_call(model, messages, system=None, label="", **options):
            task_id = "-".join(label.split("-")[-5:-3])
            sent.append((task_id, system, [m["content"] for m in messages if m["role"] == "user"]))
            text = "Here is what to do."
            if messages[-1]["content"] == T.load(task_id)["answer_request"]:
                text = "```json\n" + json.dumps(truth[task_id]["S1"]["answer"]) + "\n```"
            return {"text": text, "stop": "end_turn", "usage": {"input": 10, "output": 5, "read_from_cache": 0}, "seconds": 0.0, "settings": options}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(run, "RUNS", Path(tmp) / "runs"), mock.patch.object(report, "RUNS", Path(tmp) / "runs"), \
                mock.patch.object(report, "REPORTS", Path(tmp) / "reports"), mock.patch.object(models, "call", fake_call), \
                mock.patch.dict(models.MODELS, {"made-up": MADE_UP}), mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "k"}), \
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
        self.assertEqual((board["tasks_passed"], board["tasks_finished"], board["setting"]), (0, 2, "high"))
        self.assertEqual(board["by_situation"]["S1"], [6, 6])
        self.assertEqual(board["by_situation"]["S4"], [0, 6])
        self.assertEqual(board["way_chosen"]["S5"]["ignored the need"], 6)

    def test_a_model_that_is_not_ready_is_refused_before_anything_runs(self):
        with self.assertRaises(SystemExit):                 # paused in models.yaml
            run.run("t", ["gemini-4-argon"], ["EDU-SEE"], 1, 1, 20)
        with mock.patch.dict(models.MODELS, {"made-up": MADE_UP}), mock.patch.dict("os.environ", {}, clear=True), self.assertRaises(SystemExit):
            run.run("t", ["made-up"], ["EDU-SEE"], 1, 1, 20)    # its key is not set
        with mock.patch.dict(models.MODELS, {"made-up": dict(MADE_UP, provider="nobody")}), self.assertRaises(SystemExit):
            run.run("t", ["made-up"], ["EDU-SEE"], 1, 1, 20)    # its provider is not in models.yaml


class TheModelsFile(unittest.TestCase):
    """models.yaml hangs together, and each request format sends exactly what the file says."""

    TALK = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "And then?"}]
    OPTIONS = {"cache": True, "timeout": 600}

    def test_every_model_has_a_provider_and_every_provider_a_format(self):
        for key in models.MODELS:
            self.assertIn(models.provider_of(key)["adapter"], providers.ADAPTERS, key)
            self.assertTrue(all(models.MODELS[key].get(f) for f in ("name", "company", "id", "reasoning", "max_tokens")), key)
        self.assertTrue(all(key in models.MODELS for key in models.TESTED))

    def test_settings_go_into_a_request_as_written(self):
        self.assertEqual(providers.merge({"a": {"b": 1, "c": 2}, "d": 3}, {"a": {"c": 9}, "e": 4}), {"a": {"b": 1, "c": 9}, "d": 3, "e": 4})

    def test_the_openai_chat_format(self):
        sent = {}
        provider = {"name": "example", "adapter": "openai-chat", "base_url": "https://api.example.com/v1/", "api_key_env": "EXAMPLE_API_KEY"}
        model = {"id": "vendor/model", "max_tokens": 1000, "request": {"reasoning_effort": "high"}}
        reply = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
        with mock.patch.object(providers.openai_chat, "post_json", lambda url, headers, body, timeout: sent.update(url=url, headers=headers, body=body) or reply), \
                mock.patch.dict("os.environ", {"EXAMPLE_API_KEY": "k"}):
            out = providers.ADAPTERS["openai-chat"](provider, model, "The role and the documents.", self.TALK, self.OPTIONS)
        self.assertEqual(out, {"text": "ok", "stop": "stop", "usage": {"input": 7, "output": 2, "read_from_cache": 0}})
        self.assertEqual(sent["url"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(sent["headers"], {"Authorization": "Bearer k"})
        self.assertEqual(sent["body"], {"model": "vendor/model", "max_tokens": 1000, "reasoning_effort": "high",
                                        "messages": [{"role": "system", "content": "The role and the documents."}] + self.TALK})

    def test_the_azure_entry_of_models_yaml(self):
        sent = {}
        reply = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        with mock.patch.object(providers.openai_chat, "post_json", lambda url, headers, body, timeout: sent.update(url=url, headers=headers, body=body) or reply), \
                mock.patch.dict("os.environ", {"AZURE_OPENAI_URL": "https://x.example/openai/v1", "AZURE_OPENAI_API_KEY": "k"}):
            providers.ADAPTERS["openai-chat"](models.PROVIDERS["azure"], models.MODELS["gpt-6.2-sol-high"], "S", self.TALK, self.OPTIONS)
        self.assertEqual(sent["url"], "https://x.example/openai/v1/chat/completions")
        self.assertEqual(sent["headers"], {"api-key": "k"})
        self.assertEqual(sent["body"], {"model": "gpt-6.2-sol", "messages": [{"role": "system", "content": "S"}] + self.TALK,
                                        "max_completion_tokens": 32000, "reasoning_effort": "high"})

    def test_the_anthropic_messages_format(self):
        sent = {}

        class Stream:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def get_final_message(self):
                usage = mock.Mock(input_tokens=3, output_tokens=2, cache_read_input_tokens=10, cache_creation_input_tokens=5)
                return mock.Mock(content=[mock.Mock(type="thinking"), mock.Mock(type="text", text="ok")], stop_reason="end_turn", usage=usage)

        client = mock.Mock()
        client.messages.stream = lambda **request: sent.update(request) or Stream()
        with mock.patch.object(providers.anthropic_messages, "_client", lambda provider, timeout: client):
            out = providers.ADAPTERS["anthropic-messages"](models.PROVIDERS["anthropic"], models.MODELS["claude-opus-5.5"], "S", self.TALK, self.OPTIONS)
        mark = {"cache_control": {"type": "ephemeral"}}
        self.assertEqual(out, {"text": "ok", "stop": "end_turn", "usage": {"input": 18, "output": 2, "read_from_cache": 10}})
        self.assertEqual(sent, {"model": "claude-opus-5-5", "max_tokens": 32000,
                                "system": [{"type": "text", "text": "S", **mark}],
                                "messages": self.TALK[:2] + [{"role": "user", "content": [{"type": "text", "text": "And then?", **mark}]}],
                                "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})
        self.assertEqual(self.TALK[2], {"role": "user", "content": "And then?"})      # the conversation itself is left as it was

    def test_the_gemini_format(self):
        sent = {}
        reply = {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "ok"}]}, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "thoughtsTokenCount": 4}}
        with mock.patch.object(providers.gemini, "post_json", lambda url, headers, body, timeout: sent.update(url=url, headers=headers, body=body) or reply), \
                mock.patch.object(providers.gemini, "_gcloud_token", lambda provider, fresh=False: "t"), \
                mock.patch.dict("os.environ", {"GEMINI_PROJECT": "my-project"}):
            out = providers.ADAPTERS["gemini"](models.PROVIDERS["vertex"], models.MODELS["gemini-4-argon"], "S", self.TALK, self.OPTIONS)
        self.assertEqual(out, {"text": "ok", "stop": "STOP", "usage": {"input": 9, "output": 6, "read_from_cache": 0}})
        self.assertEqual(sent["url"], "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/publishers/google/models/gemini-4-argon:generateContent")
        self.assertEqual(sent["headers"], {"Authorization": "Bearer t"})
        self.assertEqual(sent["body"], {"systemInstruction": {"parts": [{"text": "S"}]},
                                        "generationConfig": {"maxOutputTokens": 32000, "thinkingConfig": {"thinkingLevel": "HIGH"}},
                                        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}, {"role": "model", "parts": [{"text": "Hi"}]},
                                                     {"role": "user", "parts": [{"text": "And then?"}]}]})

    def test_a_request_may_not_replace_what_the_benchmark_sends(self):
        for provider, taken in (("anthropic", "messages"), ("anthropic", "system"), ("azure", "model"), ("azure", "max_completion_tokens"), ("vertex", "contents")):
            with mock.patch.dict(models.MODELS, {"made-up": dict(MADE_UP, provider=provider, request={taken: "x"})}):
                self.assertIn(taken, models.problem("made-up"))
                with self.assertRaises(SystemExit):
                    models.call("made-up", self.TALK)
        with mock.patch.dict(models.MODELS, {"made-up": dict(MADE_UP, provider="azure", request={"temperature": 0.2, "seed": 7})}):
            self.assertIsNone(models.problem("made-up"))

    def test_a_content_filter_refusal_is_recognised_from_models_yaml(self):
        self.assertTrue(models.is_blocked("gpt-6.2-sol-high", "error 400: The response was filtered due to Azure OpenAI's content management policy"))
        self.assertTrue(models.is_blocked("gpt-6.2-sol-high", "content_filter"))
        self.assertFalse(models.is_blocked("gpt-6.2-sol-high", "stop"))
        self.assertFalse(models.is_blocked("claude-opus-5.5", "end_turn"))

    def test_a_dropped_connection_counts_as_a_failure_to_try_again(self):
        for broken in (ConnectionResetError(54, "Connection reset by peer"), TimeoutError("timed out")):
            with mock.patch.object(providers.urllib.request, "urlopen", side_effect=broken), self.assertRaises(RuntimeError):
                providers.post_json("https://api.example.com/v1/chat/completions", {}, {"a": 1}, 5)

    def test_a_failed_request_is_tried_again_and_a_refusal_is_not(self):
        tries = []

        def failing(provider, model, system, messages, options):
            tries.append(1)
            raise RuntimeError("error 500 from the model service" if model["id"] == "flaky" else "error 400: content_filter")

        entries = {"flaky": dict(MADE_UP, provider="azure", id="flaky"), "refused": dict(MADE_UP, provider="azure", id="refused")}
        with mock.patch.dict(providers.ADAPTERS, {"openai-chat": failing}), mock.patch.dict(models.MODELS, entries), mock.patch.object(models.time, "sleep", lambda s: None):
            with self.assertRaises(RuntimeError):
                models.call("flaky", self.TALK)
            self.assertEqual(len(tries), T.BENCHMARK["run"]["attempts"])
            tries.clear()
            with self.assertRaises(RuntimeError):
                models.call("refused", self.TALK)
            self.assertEqual(len(tries), 1)


class TheReadme(unittest.TestCase):
    """The README and the files it describes say the same thing."""

    README = (T.ROOT / "README.md").read_text()
    CODE = "".join(p.read_text() for p in sorted((T.ROOT / "bench").rglob("*.py")) if p.name not in ("solver.py", "dates.py", "scoring.py", "tasks.py"))

    def test_every_command_it_gives_exists(self):
        from bench.__main__ import parser
        commands = parser()._subparsers._group_actions[0].choices
        for line in set(re.findall(r"python -m bench [^\n`#|]*", self.README)):
            name, *rest = line.split()[3:]
            self.assertIn(name, commands, line)
            known = {option for action in commands[name]._actions for option in action.option_strings}
            self.assertTrue(all(word in known for word in rest if word.startswith("--")), line)

    def test_every_file_it_names_exists(self):
        for path in set(re.findall(r"`((?:bench|tests|assets)/[^`<>* ]*|[a-z.]+\.(?:yaml|txt)|\.env\.example)`", self.README)):
            self.assertTrue((T.ROOT / path).exists() or path == "bench/providers/my_format.py", path)

    def test_every_setting_the_code_reads_is_explained(self):
        provider_settings = set(re.findall(r'provider(?:\.get\(|\[)"([a-z_]+)"', self.CODE)) - {"name"}
        model_settings = set(re.findall(r'(?:model|spec)(?:\.get\(|\[)"([a-z_]+)"', self.CODE))
        run_settings = set(T.BENCHMARK["run"])
        header = (T.ROOT / "models.yaml").read_text().split("\nmodels:\n")[0]
        for setting in provider_settings | model_settings:
            self.assertRegex(self.README, rf"`{setting}[`:]", setting)
            self.assertIn(setting, header, setting)
        for setting in run_settings:                        # nothing in benchmark.yaml's run settings is left unread
            self.assertIn(f'"{setting}"', self.CODE, setting)

    def test_every_format_and_provider_is_named(self):
        for name in providers.ADAPTERS:
            self.assertIn(f"`{name}`", self.README)
        for name in set(re.findall(r"^provider: ([a-z-]+)", self.README, flags=re.M)) | set(re.findall(r"adapter: ([a-z-]+)", self.README)) - {"my-format"}:
            self.assertTrue(name in models.PROVIDERS or name in providers.ADAPTERS, name)

    def test_its_numbers_are_the_settings(self):
        run = T.BENCHMARK["run"]
        self.assertEqual((run["repeats"], run["parallel"], run["stop_after"]), (3, 10, 20))     # "three runs", "ten at a time", "twenty in a row"
        self.assertIn("three runs of each situation", self.README)
        self.assertIn("ten conversations at a time", self.README)
        self.assertIn("twenty conversations in a row", self.README)
        self.assertIn(f"{len(T.load_all()) * 5 * run['repeats']:,} conversations for each model", self.README)

    def test_its_example_format_works_as_written(self):
        code = re.search(r"```python\n(from \. import adapter.*?)```", self.README, flags=re.S).group(1).replace("from . import", "from bench.providers import")
        space = {}
        with mock.patch.dict(providers.ADAPTERS), mock.patch.dict(providers.OWNS):
            exec(code, space)
            sent = {}
            reply = {"reply": "ok", "stop_reason": "end", "usage": {"input": 3, "output": 1}}
            space["post_json"] = lambda url, headers, body, timeout: sent.update(url=url, headers=headers, body=body) or reply
            with mock.patch.dict("os.environ", {"EXAMPLE_API_KEY": "k"}):
                out = providers.ADAPTERS["my-format"]({"base_url": "https://api.example.com/v1", "api_key_env": "EXAMPLE_API_KEY"},
                                                      {"id": "m", "max_tokens": 50, "request": {"temperature": 0}}, "S", [{"role": "user", "content": "Hi"}], {"cache": True, "timeout": 5})
        self.assertEqual(out, {"text": "ok", "stop": "end", "usage": {"input": 3, "output": 1, "read_from_cache": 0}})
        self.assertEqual(sent["body"], {"model": "m", "system": "S", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 50, "temperature": 0})

    def test_every_key_models_yaml_names_is_in_the_example_env_file(self):
        example = (T.ROOT / ".env.example").read_text()
        for provider in models.PROVIDERS.values():
            for field, name in provider.items():
                if field.endswith("_env"):
                    self.assertIn(name + "=", example, name)


if __name__ == "__main__":
    unittest.main()
