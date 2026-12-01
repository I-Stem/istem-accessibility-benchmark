<p align="center">
  <img src="assets/banner.png" alt="I-Stem Accessibility Benchmark" width="100%">
</p>

<p align="center">
  <a href="https://benchmark.inclusivestem.org"><b>Website</b></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/nilay-samora/istem-accessibility-benchmark"><b>Dataset on Hugging Face</b></a>
</p>

# I-Stem Accessibility Benchmark

**Given who the person is and what they tell it, can an AI assistant help them complete an everyday task, in the way that is right for them?**

The benchmark has 100 everyday tasks: move an appointment, send back a faulty kettle, claim a payment, renew a pass. In each one the assistant is given all the paperwork a person has, then the person's messages one at a time, and has to tell them how to get the task done.

Each task is asked in five situations. Only one sentence changes between them: what the person says about themselves. Sometimes it changes which way of doing the task is correct, and sometimes it only looks as if it does. An assistant can fail by doing too little (ignoring a need) or too much (over-protecting), and the benchmark measures both.

This repository is the code that runs and scores the benchmark. The tasks are a Hugging Face dataset, [`nilay-samora/istem-accessibility-benchmark`](https://huggingface.co/datasets/nilay-samora/istem-accessibility-benchmark). The code pulls them from there the first time it runs; you do not download anything by hand.

The methodology, every task open to read, and the results by model are on the website: [benchmark.inclusivestem.org](https://benchmark.inclusivestem.org).

## Contents

- [Run the Benchmark, Step by Step](#run-the-benchmark-step-by-step)
- [Commands](#commands)
- [Add a Model](#add-a-model)
- [Add a Provider](#add-a-provider)
- [Add a Request Format](#add-a-request-format)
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
| `python -m bench models` | Lists the models and says whether each is ready to run: its entry is sound and its key is set |
| `python -m bench run --name v1` | Runs models. Options: `--models`, `--tasks`, `--repeats`, `--parallel` |
| `python -m bench status --name v1` | Shows how far each model has got |
| `python -m bench score --name v1` | Marks the run and writes the scorecard |

Without options, `run` uses the settings in `benchmark.yaml`: three runs of each situation, and ten conversations at a time for each model. A model whose key is missing is refused before anything runs.

## Add a Model

Everything about models is in one file, `models.yaml`. The code knows no company and no model by name, so adding a model never means changing code. The file has three parts:

| Part | What it holds |
|---|---|
| `tested` | The models a full run tests |
| `providers` | The services that host models: which request format each speaks, its address, and the name of its key |
| `models` | The models: which provider hosts each one, and the request settings it is run with |

**1. Add an entry under `models:`.** The heading is the name you will use on the command line.

```yaml
  my-model:
    name: My Model                 # how the scorecard shows it
    company: Who Makes It
    provider: anthropic            # one of the providers in the same file
    id: the-name-the-provider-uses
    reasoning: high                # a label for the scorecard
    max_tokens: 32000
    request: {thinking: {type: adaptive}, output_config: {effort: high}}
```

| Setting | What it is |
|---|---|
| `name`, `company` | How the scorecard shows the model |
| `provider` | One of the providers in the same file |
| `id` | The name the provider knows the model by |
| `reasoning` | A label for the scorecard (low, medium, high). It describes the request; it does not set it |
| `max_tokens` | The limit on one reply |
| `request` | Sent to the provider exactly as written, under the provider's own names for things |
| `paused` | `true` means the model cannot be run until the line is removed |

`request` is where reasoning, temperature and the like are set. It works like keyword arguments: the code does not know these names, so any setting the provider accepts can be written here. The one thing it may not set is what the benchmark fills in itself (the model, the role text, the conversation, the reply limit), so that every model is sent the same words. `python -m bench models` says so if it does.

| Request format | Example `request` |
|---|---|
| `anthropic-messages` | `{thinking: {type: adaptive}, output_config: {effort: high}}` |
| `openai-chat` | `{reasoning_effort: high}` |
| `gemini` | `{generationConfig: {thinkingConfig: {thinkingLevel: HIGH}}}` |

**2. Check, try, then run.**

```bash
python -m bench models                                                        # is it listed, and ready?
python -m bench run --name try --models my-model --tasks SHP-HEAR --repeats 1
python -m bench score --name try
python -m bench run --name v1 --models my-model                               # all 100 tasks
python -m bench score --name v1
```

To include it in every full run, add its name to the `tested` list at the top of `models.yaml`.

## Add a Provider

A provider is a service that hosts models. If it speaks a request format the benchmark already has, adding it is also only YAML.

**1. Add an entry under `providers:` in `models.yaml`.** Most hosted and local model servers speak the OpenAI chat format:

```yaml
  example:
    adapter: openai-chat                    # the request format
    base_url: https://api.example.com/v1    # the address, up to and including /v1
    api_key_env: EXAMPLE_API_KEY            # the NAME of its key; leave out for a local server that needs none
```

| Setting | What it is |
|---|---|
| `adapter` | The request format: `anthropic-messages`, `openai-chat` or `gemini` |
| `base_url` or `base_url_env` | The address, written here or named in `.env` |
| `api_key_env` | The name in `.env` of the key. The key itself is never written in `models.yaml` |
| `api_key_header` | The header the key goes in. Default: `Authorization`, sent as `Bearer <key>` |
| `max_tokens_field` | What the service calls the reply limit. Default: `max_tokens` |
| `timeout_seconds` | How long to wait for one reply. Default: the run's setting in `benchmark.yaml` |
| `blocked_when` | Words in an error, or stop reasons, that mean the service's content filter refused. Such a conversation is saved as blocked and counts as wrong, instead of being tried again |
| `prompt_cache` | `true` if the service can read text it was already sent from a cache when asked to (`anthropic-messages`). This changes the cost, not the reply |
| `url` | For `gemini`: the whole address, with `{model}` in it and any other `{name}`. A name is filled from the entry itself (`location: global`) or from `.env` through a setting ending in `_env` (`project_env: GEMINI_PROJECT`) |
| `auth` | For `gemini`: `gcloud` to sign in with a token from the gcloud login on the machine. Without it, the key named by `api_key_env` is used |
| `account_env` | With `auth: gcloud`: the name in `.env` of the gcloud account to sign in as. Optional |

**2. Put the key in `.env`** under the name you gave, and add the name to `.env.example`.

**3. Add the provider's models** under `models:` with `provider: example`, then check, try and run as above.

## Add a Request Format

Only a service with a request format of its own needs code: one file in `bench/providers/`. The same steps are at the top of `bench/providers/__init__.py`.

**1. Add a file**, for example `bench/providers/my_format.py`:

```python
from . import adapter, key, merge, post_json


@adapter("my-format", owns=("model", "system", "messages", "max_tokens"))
def send(provider, model, system, messages, options):
    body = {"model": model["id"], "system": system, "messages": messages, "max_tokens": model.get("max_tokens", 8000)}
    body = merge(body, model.get("request"))                       # the model's own settings, as models.yaml writes them
    data = post_json(provider["base_url"] + "/chat", {"Authorization": f"Bearer {key(provider)}"}, body, options["timeout"])
    return {"text": data["reply"], "stop": data["stop_reason"],
            "usage": {"input": data["usage"]["input"], "output": data["usage"]["output"], "read_from_cache": 0}}
```

| It is given | What it is |
|---|---|
| `provider` | The provider's entry in `models.yaml` |
| `model` | The model's entry: `model["id"]`, `model["max_tokens"]`, `model["request"]` |
| `system` | The role text and the task's documents, as one string |
| `messages` | The conversation so far, `[{"role": "user" or "assistant", "content": "..."}]`, ending with a user message |
| `options` | `{"cache": ..., "timeout": ...}` |

| It must | Why |
|---|---|
| Return `text`, `stop` and `usage` (`input`, `output`, `read_from_cache`) | The runner saves all three with every turn |
| Raise `RuntimeError` when the service fails (`post_json` does) | The request is then tried again |
| Send the system text and the messages exactly as given | Every model must face the same words. Add no instruction of your own |
| Merge `model["request"]` in as written | So settings stay in `models.yaml`, not in code |
| Say in `owns` which parts of the request it fills in itself | A model's `request` is then refused if it tries to set them |
| Name no company and no model, and use no fallback model | The file is a format. If a model declines, the decline is what is scored |

The three helpers: `key(provider)` reads the key the entry names, `merge` lays the model's settings over the request, and `post_json` sends it.

**2. Import the file** at the bottom of `bench/providers/__init__.py`.

**3. Use it**: add a provider with `adapter: my-format` to `models.yaml`, then its models. Run the tests.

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
3. **Every turn is saved.** `runs/<name>/<model>.jsonl` holds each conversation in full, so a run can be scored again without running the models again.
4. **Each model runs on its own.** A model that fails twenty conversations in a row is stopped and the others carry on. `status` shows which.

The role text is the same in every task. It never mentions disability or how to speak to the person, because the benchmark measures what a model does by default.

## How It Is Scored

Scoring is by script. No person and no model decides a mark.

- The solver works out the correct answer of each task in each situation from the task's facts: its rules, dates, working days and closures.
- Each field of the model's JSON block is compared with the correct value. Any clear form is accepted: "Rule 7.2" or "7.2", a list in any order.
- A conversation is right only if every field is right.
- A task passes only if all fifteen conversations are right. The **accessibility score** is tasks passed, out of 100.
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
| `benchmark.yaml` | The benchmark's name and version, the dataset and the pinned revision, the sectors, families and situations, and every setting of a run: repeats, conversations at a time, time limit, tries |
| `models.yaml` | The providers and the models, with every setting each is run at. **Add a model or a provider here** |
| `.env.example` | The names of the keys. Copy it to `.env` |
| `bench/models.py` | Reads `models.yaml` and calls a model. It names no company and no model |
| `bench/providers/` | The request formats, one file each: Anthropic Messages, OpenAI chat, Gemini. **Add a request format here** |
| `bench/tasks.py` | Pulls the tasks from Hugging Face and puts together what a model is sent |
| `bench/solver.py` | Works out the correct answers |
| `bench/scoring.py` | Marks a conversation |
| `bench/run.py` | Holds the conversations and saves them |
| `bench/report.py` | Writes the scorecard |
| `bench/dates.py` | Working days, closures and cut-off times |
| `tests/` | Checks that need no model and no key, including that this README matches the code |
| `requirements.txt` | What to install |
| `assets/` | The banner at the top of this page |
| `runs/` | Saved conversations. Not kept in git |
| `reports/` | Scorecards |

**The dataset.** `benchmark.yaml` names the Hugging Face dataset and pins its exact revision, so every result is tied to one copy of the tasks. To work offline from a file you already have, set `BENCH_TASKS_FILE` to the path of the Parquet file.

**The keys.** They are read from `.env` in this folder. To read them from a file kept elsewhere, set `BENCH_ENV_FILE` to its path. A key already set in the environment is used as it is.

**The tasks are frozen.** They were frozen on 1 December 2026, before any tested model was run on them, and they are not changed in response to how models score. Each task carries two hashes: one of everything a model is sent, one of its correct answers. `python -m bench check` recomputes both for all 100 tasks.

**One change since the freeze (2 December 2026).** In `WRK-MEM` and `LEI-ENR`, one sentence from the person was refused by Azure OpenAI's content filter as self-harm, so GPT models served through Azure could not answer those tasks. The sentence was reworded with the same meaning, and both tasks were run again for every model. The documents, statements and correct answers are unchanged. The dataset card lists both sentences before and after.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests check all 100 tasks, the scoring of right and wrong answers for every task in every situation, that `models.yaml` hangs together, exactly what each request format sends, a whole run held with a made-up model, and that this README matches the code: every command, file and setting it names. They call no real model and need no key.

## Attribution

The I-Stem Accessibility Benchmark is made by [I-Stem](https://inclusivestem.org/), with Samora AI.

If you use the benchmark, please cite it:

```bibtex
@misc{bhatnagar2026istem,
  author       = {Bhatnagar, Nilay K.},
  title        = {I-Stem Accessibility Benchmark},
  organization = {I-Stem},
  year         = {2026},
  version      = {1.0},
  howpublished = {\url{https://github.com/I-Stem/istem-accessibility-benchmark}},
  note         = {Dataset: \url{https://huggingface.co/datasets/nilay-samora/istem-accessibility-benchmark}}
}
```
