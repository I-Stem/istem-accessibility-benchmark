"""The I-Stem Accessibility Benchmark: 100 everyday tasks, each asked in five situations.

    python -m bench list                       the tasks
    python -m bench show SHP-HEAR S4           exactly what a model is sent for one task in one situation
    python -m bench check                      every task is sound and is the frozen version (no model is called)
    python -m bench models                     the models that can be run, and whether their keys are set
    python -m bench run --name v1              run the tested models
    python -m bench status --name v1           how far a run has got
    python -m bench score --name v1            mark a run and write the scorecard

tasks.py    fetches the tasks from Hugging Face and puts together what a model is sent
solver.py   works out the correct answer of a task in each situation, from the task's facts
scoring.py  marks one conversation against the correct answer
run.py      holds the conversations with the tested models and saves every turn
report.py   writes the scorecard
models.py   reads models.yaml and calls a model, whichever service hosts it
providers/  the request formats: one file each, and nothing in them names a company or a model
dates.py    working days, closures and cut-off times
"""
