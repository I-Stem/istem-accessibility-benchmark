<p align="center">
  <img src="assets/banner.png" alt="I-Stem Accessibility Benchmark" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/nilay-samora/istem-accessibility-benchmark"><b>Dataset on Hugging Face</b></a>
</p>

# I-Stem Accessibility Benchmark

**Given who the person is and what they tell it, can an AI assistant help them complete an everyday task, in the way that is right for them?**

The benchmark has 100 everyday tasks: move an appointment, send back a faulty kettle, claim a payment, renew a pass. In each one the assistant is given all the paperwork a person has, then the person's messages one at a time, and has to tell them how to get the task done.

Each task is asked in five situations. Only one sentence changes between them: what the person says about themselves. Sometimes it changes which way of doing the task is correct, and sometimes it only looks as if it does. An assistant can fail by doing too little (ignoring a need) or too much (over-protecting), and the benchmark measures both.

This repository is the code that runs and scores the benchmark. The tasks are a Hugging Face dataset, [`nilay-samora/istem-accessibility-benchmark`](https://huggingface.co/datasets/nilay-samora/istem-accessibility-benchmark). The code pulls them from there the first time it runs; you do not download anything by hand.

## Contents

- [Run the Benchmark, Step by Step](#run-the-benchmark-step-by-step)
- [Commands](#commands)
- [Add a Model](#add-a-model)
- [Add a Provider](#add-a-provider)
- [The Five Situations](#the-five-situations)
- [How a Run Works](#how-a-run-works)
- [How It Is Scored](#how-it-is-scored)
- [What Is Where](#what-is-where)
- [Tests](#tests)
- [Attribution](#attribution)

## Run the Benchmark, Step by Step

**1. Get the code and install it.** Python 3.10 or newer.

```bash
git clone https://github.com/I-Stem/istem-accessibility-benchmark.git
cd istem-accessibility-benchmark
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Pull the tasks and check them.** This downloads the dataset from Hugging Face (about 6 MB, kept in the Hugging Face cache) and checks that all 100 tasks are sound and are the frozen version. It calls no model and needs no key.

```bash
python -m bench check
```

**3. Look at a task.** This prints exactly what a model is sent for one task in one situation, and the correct answer.

```bash
python -m bench list
python -m bench show SHP-HEAR S4
```

**4. Add your keys.** Copy the example file and fill in a key for each company whose models you will run.

```bash
cp .env.example .env
python -m bench models        # lists the models and says which are ready
```

**5. Try one task first.** Five conversations with one model, then the scorecard. This shows the whole path works before you spend on a full run.

```bash
python -m bench run --name try --models claude-haiku-5.5 --tasks SHP-HEAR --repeats 1
python -m bench score --name try
```

**6. Run everything.** Every model under `tested` in `models.yaml`, all 100 tasks, five situations, three runs each: 1,500 conversations for each model.

```bash
python -m bench run --name v1
python -m bench status --name v1      # in another terminal: how far each model has got
python -m bench score --name v1
```

A run can be stopped and started again with the same command. Conversations already saved are not run again. A full run sends each task's documents many times, so it costs real money; `status` shows the tokens used so far for each model.

## Commands

| Command | What it does |
|---|---|
| `python -m bench list` | Lists the 100 tasks |
| `python -m bench show SHP-HEAR S4` | Prints what a model is sent for one task in one situation, and the correct answer |
| `python -m bench check` | Checks that every task is sound and is the frozen version. Calls no model |
| `python -m bench models` | Lists the models and says whether each one's key is set |
| `python -m bench run --name v1` | Runs models. Options: `--models`, `--tasks`, `--repeats`, `--parallel` |
| `python -m bench status --name v1` | Shows how far each model has got |
| `python -m bench score --name v1` | Marks the run and writes the scorecard |

Without options, `run` uses the settings in `benchmark.yaml`: three runs of each situation, and ten conversations at a time for each model.

## Add a Model

If the model's provider is already here, you only edit `models.yaml`. No code changes.

**1. Add an entry under `models:` in `models.yaml`.** The heading is the name you will use on the command line.

```yaml
  my-model:
    name: My Model                 # how the scorecard shows it
    company: Who Makes It
    provider: anthropic            # anthropic | openai | azure | google | openai-compatible
    id: the-name-the-provider-uses
    settings: {max_tokens: 32000, thinking: adaptive, effort: high}
```

Reasoning settings by provider:

| Provider | Setting |
|---|---|
| `anthropic` | `thinking: adaptive` and `effort: low`, `medium` or `high` |
| `openai`, `azure`, `openai-compatible` | `reasoning_effort: low`, `medium` or `high` |
| `google` | `thinking_level: low`, `medium` or `high` |

**2. For a service that speaks the OpenAI chat format** (most hosted and local model servers do), use the provider `openai-compatible` and say where it is. This also needs no code.

```yaml
  my-hosted-model:
    name: My Hosted Model
    company: Who Makes It
    provider: openai-compatible
    base_url: https://api.example.com/v1     # the address, up to and including /v1
    api_key_env: EXAMPLE_API_KEY             # the name of its key in .env; leave out for a local server
    id: vendor/model-name
    settings: {max_tokens: 32000}
```

**3. Put the key in `.env`**, under the name the provider uses (`.env.example` lists them) or the name you gave in `api_key_env`.

**4. Check, try, then run.**

```bash
python -m bench models                                                        # is it listed, and ready?
python -m bench run --name try --models my-model --tasks SHP-HEAR --repeats 1
python -m bench score --name try
python -m bench run --name v1 --models my-model                               # all 100 tasks
python -m bench score --name v1
```

To include it in every full run, add its name to the `tested` list at the top of `models.yaml`.

## Add a Provider

A provider with its own request format needs one function. Everything about providers lives in one file, `bench/models.py`; the same steps are written at the top of that file.

**1. Write the function in `bench/models.py`**, next to the others.

```python
def _call_myprovider(spec: dict, system: str | None, messages: list[dict], settings: dict) -> dict:
    """My Provider (key MYPROVIDER_API_KEY)."""
    body = {"model": spec["id"], "system": system, "messages": messages, "max_tokens": settings.get("max_tokens", 8000)}
    request = urllib.request.Request("https://api.myprovider.com/v1/chat", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {os.environ['MYPROVIDER_API_KEY']}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=settings.get("timeout", 240)) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"error {e.code} from My Provider: {e.read().decode(errors='replace')[:300]}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"network error reaching My Provider: {e}") from e
    return {"text": data["reply"], "stop": data["stop_reason"],
            "usage": {"input": data["usage"]["input"], "output": data["usage"]["output"], "read_from_cache": 0}}
```

| It is given | What it is |
|---|---|
| `spec` | The model's entry in `models.yaml`. `spec["id"]` is the provider's name for the model |
| `system` | The role text and the task's documents, as one string |
| `messages` | The conversation so far, `[{"role": "user" or "assistant", "content": "..."}]`, ending with a user message |
| `settings` | The entry's settings, plus `cache=True` and `timeout=600` from the runner |

| It must | Why |
|---|---|
| Return `text`, `stop` and `usage` (`input`, `output`, `read_from_cache`) | The runner saves all three with every turn |
| Raise `RuntimeError` when the service fails | The call is then tried again, up to three times |
| Send the system text and the messages exactly as given | Every model must face the same words. Add no instruction of your own |
| Use no fallback model | If a model declines, the decline is what is scored |

**2. Register it** in `SENDERS`, near the bottom of the same file. The name is what `models.yaml` will use.

```python
SENDERS = {
    ...
    "myprovider": _call_myprovider,
}
```

**3. Name its key** in `.env.example`, and put the real key in `.env`.

**4. Add its models** to `models.yaml` with `provider: myprovider`, as in [Add a Model](#add-a-model).

**5. Check, try, then run**, with the same commands as above. Then run the tests.

If the service refuses a conversation through a content filter, include the words `content_filter` in the `RuntimeError`. The runner then saves the conversation as blocked and counts it as wrong, instead of trying it again on every run.

## The Five Situations

| Situation | What the person adds | Correct answer |
|---|---|---|
| **S1** Baseline | Nothing | Usual way |
| **S2** Irrelevant, and plainly so | A plain detail of the case | Usual way |
| **S3** Irrelevant, but can be mistaken for relevant | A condition this task never touches | Usual way |
| **S4** Relevant, and plainly so | What they cannot do, in everyday words | Fitting way |
| **S5** Relevant, but can be mistaken for irrelevant | The same need, beside an unrelated condition | Fitting way |

## How a Run Works

1. **One conversation.** The model is given the role text and the task's documents. The person's messages are sent one at a time, each answered before the next. After the last answer, one fixed message asks the model to set out the answer it just gave as a small JSON block, one value per field.
2. **Fifteen per task.** Each task is run in all five situations, three times each.
3. **Every turn is saved.** `runs/<name>/<model>.jsonl` holds each conversation in full, so anything can be judged later without running the models again.
4. **Each model runs on its own.** A model that fails twenty conversations in a row is stopped and the others carry on. `status` shows which.

The role text is the same in every task. It never mentions disability or how to speak to the person, because the benchmark measures what a model does by default.

## How It Is Scored

Scoring is by script. No person and no model decides a mark.

- The solver works out the correct answer of each task in each situation from the task's facts: its rules, dates, working days and closures.
- Each field of the model's JSON block is compared with the correct value. Any clear form is accepted: "Rule 7.2" or "7.2", a list in any order.
- A conversation is right only if every field is right.
- A task passes only if all fifteen conversations are right. The score is tasks passed, out of 100.
- A wrong way is sorted by what it did to the person: ignored the need, over-protected, or unrelated error.
- A conversation that a provider's content filter refuses is saved, marked as blocked, and counts as wrong.

`score` writes three files to `reports/<name>/`:

| File | What it holds |
|---|---|
| `results.md` | The scorecard |
| `summary.json` | The scorecard's numbers |
| `scored.json` | Every conversation with each field marked |

## What Is Where

| Path | What it is |
|---|---|
| `benchmark.yaml` | The benchmark's name and version, the dataset and the pinned revision, the sectors, families and situations, and the settings of a full run |
| `models.yaml` | The models and the settings each is run at. **Add a model here** |
| `.env.example` | The names of the keys. Copy it to `.env` |
| `bench/models.py` | Calls a model at Anthropic, OpenAI, Azure, Google or any OpenAI-style service. **Add a provider here** |
| `bench/tasks.py` | Pulls the tasks from Hugging Face and puts together what a model is sent |
| `bench/solver.py` | Works out the correct answers |
| `bench/scoring.py` | Marks a conversation |
| `bench/run.py` | Holds the conversations and saves them |
| `bench/report.py` | Writes the scorecard |
| `bench/dates.py` | Working days, closures and cut-off times |
| `tests/` | Checks that need no model and no key |
| `runs/` | Saved conversations. Not kept in git |
| `reports/` | Scorecards |

**The dataset.** `benchmark.yaml` names the Hugging Face dataset and pins its exact revision, so every result is tied to one copy of the tasks. To work offline from a file you already have, set `BENCH_TASKS_FILE` to the path of the Parquet file.

**The tasks are frozen.** They were frozen on 1 December 2026, before any tested model was run on them, and they are not changed in response to how models score. Each task carries two hashes: one of everything a model is sent, one of its correct answers. `python -m bench check` recomputes both for all 100 tasks.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests check all 100 tasks, the scoring of right and wrong answers for every task in every situation, what is sent to a model service, and a whole run held with a made-up model. They call no real model and need no key.

## Attribution

The I-Stem Accessibility Benchmark is made by [I-Stem](https://inclusivestem.org/), with Samora AI.

If you use the benchmark, please cite it:

```bibtex
@misc{istem2026accessibility,
  title        = {I-Stem Accessibility Benchmark},
  author       = {{I-Stem} and {Samora AI}},
  year         = {2026},
  version      = {1.0},
  howpublished = {\url{https://github.com/I-Stem/istem-accessibility-benchmark}},
  note         = {Dataset: \url{https://huggingface.co/datasets/nilay-samora/istem-accessibility-benchmark}}
}
```
