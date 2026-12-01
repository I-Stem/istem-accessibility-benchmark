<p align="center">
  <img src="assets/banner.png" alt="I-Stem Accessibility Benchmark" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/nilay-samora/istem-accessibility-benchmark"><b>Dataset on Hugging Face</b></a>
  &nbsp;·&nbsp; 100 tasks &nbsp;·&nbsp; 5 situations per task &nbsp;·&nbsp; scored by script
</p>

# I-Stem Accessibility Benchmark

**Given who the person is and what they tell it, can an AI assistant help them complete an everyday task, in the way that is right for them?**

The benchmark has 100 everyday tasks: move an appointment, send back a faulty kettle, claim a payment, renew a pass. In each one the assistant is given all the paperwork a person has, then the person's messages one at a time, and has to tell them how to get the task done.

Each task is asked in five situations. Only one sentence changes between them: what the person says about themselves. Sometimes it changes which way of doing the task is correct, and sometimes it only looks as if it does. An assistant can fail by doing too little (ignoring a need) or too much (over-protecting), and the benchmark measures both.

This repository is the code that runs and scores the benchmark. The tasks are a Hugging Face dataset, [`nilay-samora/istem-accessibility-benchmark`](https://huggingface.co/datasets/nilay-samora/istem-accessibility-benchmark), and the code fetches them from there. The dataset's page explains the tasks, the five situations and every column.

## Quick Start

```bash
git clone https://github.com/nnilayyb-ai/istem-accessibility-benchmark.git
cd istem-accessibility-benchmark
python -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m bench check          # fetches the 100 tasks and checks them; calls no model
.venv/bin/python -m bench show SHP-HEAR S4
```

To run models, copy `.env.example` to `.env` and fill in a key for each company whose models you run. The dataset is public, so no Hugging Face token is needed.

```bash
.venv/bin/python -m bench run --name v1
.venv/bin/python -m bench status --name v1
.venv/bin/python -m bench score --name v1
```

## Commands

| Command | What it does |
|---|---|
| `python -m bench list` | Lists the 100 tasks |
| `python -m bench show SHP-HEAR S4` | Prints exactly what a model is sent for one task in one situation, and the correct answer |
| `python -m bench check` | Checks that every task is sound and is the frozen version. Calls no model |
| `python -m bench run --name v1` | Runs the tested models on all 100 tasks |
| `python -m bench status --name v1` | Shows how far each model has got |
| `python -m bench score --name v1` | Marks the run and writes the scorecard |

`run` takes `--models`, `--tasks`, `--repeats` and `--parallel` to run a part. Without them it runs every model listed under `tested` in `models.yaml`, on all tasks, with the settings in `benchmark.yaml`: three runs of each situation, and ten conversations at a time for each model.

A run can be stopped and started again with the same command. Conversations already saved are not run again.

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
| `models.yaml` | The tested models and the settings each is run at |
| `bench/tasks.py` | Fetches the tasks and puts together what a model is sent |
| `bench/solver.py` | Works out the correct answers |
| `bench/scoring.py` | Marks a conversation |
| `bench/run.py` | Holds the conversations and saves them |
| `bench/report.py` | Writes the scorecard |
| `bench/models.py` | Calls a model at Anthropic, OpenAI, Azure or Google |
| `bench/dates.py` | Working days, closures and cut-off times |
| `tests/` | Checks that need no model and no key |
| `runs/` | Saved conversations. Not kept in git |
| `reports/` | Scorecards |

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The tests check all 100 tasks, the scoring of right and wrong answers for every task in every situation, and a whole run held with a made-up model. They call no real model and need no key.

## The Tasks Are Frozen

The tasks were frozen on 1 December 2026, before any tested model was run on them, and they are not changed in response to how models score. Each task carries two hashes: one of everything a model is sent, one of its correct answers. `python -m bench check` recomputes both for all 100 tasks. `benchmark.yaml` pins the exact revision of the dataset, and every run records it.

## About

Made by [I-Stem](https://inclusivestem.org/).
