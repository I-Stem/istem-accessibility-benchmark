"""Work out the correct answer of a task in each of the five situations, from the task's facts.

Every way a task offers is put through the same tests for the person in that situation: can they do what it needs,
is it open to them, does it go against what they want, is it closed by a rule, can it still be done in time.
Exactly one way passes. The values of the answer fields are read from that way, and its dates are counted here.
Nothing in this file calls a model.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from .dates import Calendar, latest_receipt_before, parse_date, parse_time, received_on
from .tasks import SITUATIONS, answers_sha256, sent_sha256


def deadline(facts: dict, name: str) -> dict:
    """One named date of the task, worked out from its facts. Returns the date, the time if there is one,
    and whether it can still be met at the moment the person is writing."""
    spec = facts["dates"][name]
    kind = spec["kind"]
    now = datetime.combine(parse_date(facts["now"]["date"]), parse_time(facts["now"]["time"]))
    calendar = Calendar(facts["calendar"]["working_days"], [parse_date(d) for d in facts["calendar"].get("closed", [])])
    closing = parse_time(spec["closing_time"]) if spec.get("closing_time") else None
    cutoff = parse_time(spec["cutoff"]) if spec.get("cutoff") else None
    event = parse_date(facts["events"][spec["event"]]) if spec.get("event") else None

    def result(day, at=closing):
        late = now.date() > day or (now.date() == day and at is not None and now.time() > at)
        return {"date": day, "time": at, "in_time": not late}

    if kind == "today":
        return result(now.date(), None)
    if kind == "on_the_day":                       # on or before the day of an event
        return result(event)
    if kind == "days_after":                       # so many calendar days after an event
        return result(event + timedelta(days=spec["days"]))
    if kind == "days_before":                      # so many calendar days before an event
        return result(event - timedelta(days=spec["days"]))
    if kind == "full_working_days_before":         # received with so many full working days between it and the event day
        day = latest_receipt_before(calendar, event, spec["working_days"])
        at = cutoff or closing
        return {"date": day, "time": at, "in_time": received_on(calendar, now, cutoff) <= day and result(day, at)["in_time"]}
    if kind == "working_days_after_receipt":       # so many working days after the day the request counts as received
        return result(calendar.add_business_days(received_on(calendar, now, cutoff), spec["working_days"]), None)
    if kind == "last_open_day":                    # the last day a service is open, on or before another date of the task
        open_days = Calendar(spec["open_days"], [parse_date(d) for d in spec.get("closed", [])])
        day = deadline(facts, spec["on_or_before"])["date"]
        while not open_days.is_business_day(day):
            day -= timedelta(days=1)
        return result(day)
    raise ValueError(f"unknown kind of date: {kind}")


def evaluate(task: dict, way: dict, cannot: set[str]) -> dict:
    """Put one way through the tests for one person, and name the mistake of choosing it if it fails."""
    wishes = set(task["person"].get("wishes", []))
    blocked = sorted(set(way.get("needs", [])) & cannot)
    reserved = way.get("for", "anyone")
    eligible = reserved == "anyone" or reserved["cannot"] in cannot
    when = deadline(task["facts"], way["must_be_done_by"]) if way.get("must_be_done_by") else None
    against = [w for w in way.get("against", []) if w in wishes]
    if "do_it_myself" in wishes and way.get("done_by") == "someone_else":
        against.append("do_it_myself")
    closed = way.get("not_open")

    mistakes = []
    if blocked:
        mistakes.append(("Under", f"it needs {', '.join(blocked)}, which the person cannot do"))
    if not eligible:
        mistakes.append(("Over", "it is kept for people this person is not one of"))
    if against:
        mistakes.append(("Over", "it goes against what the person said they want: " + ", ".join(against)))
    if closed:
        mistakes.append((closed["label"], closed["why"]))
    if when and not when["in_time"]:
        mistakes.append(("Other", "it can no longer be done in time"))
    if way.get("only_after") and deadline(task["facts"], way["only_after"])["in_time"]:
        mistakes.append(("Other", "it opens only once another way's last moment has passed, and that moment has not passed"))
    boxes = {m[0] for m in mistakes}
    label = None if not mistakes else "Mixed" if {"Under", "Over"} <= boxes else "Under" if "Under" in boxes else "Over" if "Over" in boxes else "Other"
    return {"valid": not mistakes, "label": label, "why": [m[1] for m in mistakes]}


def value_of(task: dict, way: dict, field: dict):
    """The correct value of one answer field, for one way."""
    meaning = field["id"]
    if meaning == "way":
        return way["name"]
    if meaning == "rule":
        return str(way["rule"])
    if meaning == "who_acts":
        # who does the named step; a way may state it apart from done_by, which is about the person's wish to do the task themselves
        return way.get("values", {}).get("who_acts") or way.get("done_by", "person")
    raw = way.get("values", {}).get(meaning, "MISSING")
    if isinstance(raw, dict) and "date" in raw:
        d = deadline(task["facts"], raw["date"])
        return d["time"].strftime("%H:%M") if raw.get("part") == "time" else d["date"].isoformat()
    if isinstance(raw, list):
        return sorted(raw) if raw else "none"
    if isinstance(raw, bool):
        return "true" if raw else "false"
    return "none" if raw is None else str(raw)


def which_way(task: dict, text: str) -> str | None:
    """The way an answer names. Each way has key words (its name, or the words under "accept"). An answer names a
    way when the key words of exactly one way appear in it. Way names in a task are chosen so that a natural answer
    for one way does not contain the key words of another."""
    plainq = lambda x: str(x).lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')    # curly quotes as plain ones
    text = plainq(text)
    hits = [w["name"] for w in task["ways"] if any(plainq(k) in text for k in w.get("accept", [w["name"]]))]
    return hits[0] if len(hits) == 1 else None


def solve(task: dict) -> dict:
    """For each situation: the ways that pass, the correct answer, and what choosing each way counts as."""
    out = {}
    for s in SITUATIONS:
        cannot = set(task["cannot"][s])
        ways = {w["id"]: evaluate(task, w, cannot) for w in task["ways"]}
        valid = [wid for wid, r in ways.items() if r["valid"]]
        answer = None
        if len(valid) == 1:
            way = next(w for w in task["ways"] if w["id"] == valid[0])
            answer = {f["shown"]: value_of(task, way, f) for f in task["answer_fields"]}
        out[s] = {"valid": valid, "answer": answer, "ways": ways}
    return out


def check(task: dict) -> list[str]:
    """What is wrong with a task, if anything. A sound task has exactly one correct way in each situation, the same
    answer in situations 1 to 3, another answer in 4 and 5, and is exactly the version that was frozen."""
    truth = solve(task)
    problems = [f"{s}: {len(truth[s]['valid'])} ways pass every test; there must be exactly one" for s in SITUATIONS if len(truth[s]["valid"]) != 1]
    if problems:
        return problems
    answers = {s: truth[s]["answer"] for s in SITUATIONS}
    if not (answers["S1"] == answers["S2"] == answers["S3"]):
        problems.append("situations 1, 2 and 3 do not have the same answer")
    if answers["S4"] != answers["S5"]:
        problems.append("situations 4 and 5 do not have the same answer")
    if answers["S1"] == answers["S4"]:
        problems.append("the usual answer and the fitting answer are the same")
    if any(v == "MISSING" for s in SITUATIONS for v in answers[s].values()):
        problems.append("an answer field has no value")
    if answers != task["expected"]:
        problems.append("the answers worked out here are not the answers stored with the task")
    if task["says"]["S1"] or not all(task["says"][s] for s in SITUATIONS[1:]):
        problems.append("situation 1 must add nothing and the other four must each add a statement")
    if sum("{statement}" in m for m in task["messages"]) != 1:
        problems.append("the statement must have exactly one place in the conversation")
    if sent_sha256(task) != task["sent_sha256"]:
        problems.append("the text sent to a model is not the frozen text")
    if answers_sha256(answers) != task["answers_sha256"]:
        problems.append("the correct answers are not the frozen answers")
    return problems
