"""Compare like-for-like runs and format one compact Slack message."""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from tests.metrics import Timings

HISTORY = Path("/integration-history")
WINDOW = 7
MIN_RUNS = 3


@dataclass
class Result:
    name: str
    status: str
    ms: int
    task_ids: list[str]
    detail: str = ""

    @property
    def label(self):
        return self.name.removeprefix("test_").replace("_", " ").replace("gpu", "GPU")


def _history(directory, sample, save):
    """Only numeric summaries of passing runs go on the workspace volume."""
    tests = {k for k in sample if k.startswith("test_")}
    previous = []
    for path in sorted(directory.glob("timing-v2-*.json"), reverse=True)[:30]:
        try:
            row = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        if not isinstance(row, dict) or "suite" not in row:
            continue
        if any(type(v) is not int or not 0 <= v < 86_400_000 for v in row.values()):
            continue
        if {k for k in row if k.startswith("test_")} == tests:
            previous.append(row)
            if len(previous) == WINDOW:
                break

    if save:
        # Separate files avoid a read-modify-write race on overlapping runs.
        (directory / f"timing-v2-{time.time_ns()}.json").write_text(json.dumps(sample))
    return previous


def _duration(ms):
    return f"{ms / 1000:.1f}s" if ms >= 1000 else f"{ms:.0f} ms"


def _baselines(sample, previous):
    baselines = {}
    for key in sample:
        history = [row[key] for row in previous if key in row]
        if len(history) >= MIN_RUNS:
            baselines[key] = median(history)
    return baselines


def _change(value, baseline):
    if not baseline:
        return ""
    percent = round(100 * (value - baseline) / baseline)
    return f" ({percent:+d}%)" if percent else ""


def _comparison(sample, baselines, results):
    """Use a relative threshold and a noise floor for each kind of timing."""
    changes = []
    labels = {"suite": ("Suite", 5000), "p50": ("Startup p50", 100), "p95": ("Startup p95", 250)}
    labels.update({r.name: (r.label.capitalize(), 1000) for r in results})
    for key, baseline in baselines.items():
        label, floor = labels[key]
        value = sample[key]
        delta = value - baseline
        if delta >= max(floor, 0.30 * baseline):
            changes.append((delta, f"{label} {_duration(baseline)} → *{_duration(value)}*"))
    return [line for _, line in sorted(changes, reverse=True)]


def _section(text):
    return {"type": "section", "text": {"type": "mrkdwn", "text": text}}


def _context(text):
    return {"type": "context", "elements": [{"type": "mrkdwn", "text": text}]}


def _startup(active, timings):
    tasks = {task for r in active for task in r.task_ids}
    starts = sorted(timings.values("startup_ms"))
    complete = (
        all(r.task_ids for r in active)
        and timings.resolved_tasks == len(tasks)
        and len(starts) == timings.containers
    )
    if not starts:
        return {}, False, "Unavailable"
    coverage = (
        f"{len(starts)} starts"
        if complete
        else f"{len(starts)}/{timings.containers} starts, partial"
    )
    return (
        {"p50": round(median(starts)), "p95": starts[math.ceil(0.95 * len(starts)) - 1]},
        complete,
        coverage,
    )


def _table(results, timings, baselines):
    """Keep names and totals on the left so they stay together on narrow screens."""
    columns = [
        ("Queue", "scheduling_ms"),
        ("Image", "image_ms"),
        ("Start", "startup_ms"),
        ("Exec", "runner_ms"),
    ]
    width = max(len(r.name) for r in results)
    delta = "     Δ" if baselines else ""
    rows = [
        f"  {'Test':<{width}}  Total{delta} Tasks" + "".join(f"{name:>6}" for name, _ in columns)
    ]
    for result in results:
        if result.status == "skip":
            rows.append(f"– {result.name:<{width}}   SKIP  {result.detail}")
            continue
        mark = "✓" if result.status == "pass" else "✗"
        row = f"{mark} {result.name:<{width}} {result.ms / 1000:5.1f}s"
        if baselines:
            base = baselines.get(result.name)
            diff = f"{(result.ms / base - 1):+.0%}" if base else "—"
            row += f"{diff:>6}"
        tasks = [timings.by_task.get(t, {}) for t in result.task_ids]
        row += f"{len(tasks) or '—':>6}"
        for _, key in columns:
            values = [task[key] for task in tasks if key in task]
            row += f"{round(median(values)) if values else '—':>6}"
        rows.append(row)
    return "```\n" + "\n".join(rows) + "\n```"


def build(results: list[Result], elapsed_ms: int, timings: Timings, directory=HISTORY):
    active = [r for r in results if r.status != "skip"]
    failed = [r for r in active if r.status == "fail"]
    skipped = [r for r in results if r.status == "skip"]
    passed = len(active) - len(failed)
    startup, complete, coverage = _startup(active, timings)
    sample = {"suite": elapsed_ms, **{r.name: r.ms for r in active}}
    if complete:
        sample.update(startup)
    save = bool(active) and not failed
    try:
        previous = _history(directory, sample, save)
    except OSError:
        previous = None
    baselines = _baselines(sample, previous or []) if save else {}
    changes = _comparison(sample, baselines, results)
    if previous is None:
        baseline = "Timing history unavailable"
    elif len(previous) < MIN_RUNS:
        baseline = f"Building baseline · {len(previous) + int(save)}/{MIN_RUNS} passing runs"
    else:
        baseline = f"Baseline · median of {len(previous)} passing runs"

    icon = ":x:" if failed else ":warning:" if changes or not active else ":white_check_mark:"
    duration = f"*{_duration(elapsed_ms)}*" + _change(elapsed_ms, baselines.get("suite"))
    counts = [f"*{passed}/{len(active)} passed*"]
    if failed:
        counts.append(f"*{len(failed)} failed*")
    if skipped:
        counts.append(f"{len(skipped)} skipped")
    lines = [f"{icon}  *Staging integration tests*   ·   {duration}", "   ·   ".join(counts)]
    for result in failed:
        lines.append(f":x:  `{result.name}`   {result.detail or 'Failed'}")
    if changes:
        lines.append("*Slower*   " + "   ·   ".join(changes[:2]))
        if len(changes) > 2:
            lines[-1] += f"   +{len(changes) - 2} more"
    percentiles = [
        f"{key} *{_duration(ms)}*" + _change(ms, baselines.get(key)) for key, ms in startup.items()
    ]
    lines.append("*Timing*   " + "   ·   ".join([coverage, *percentiles]))
    if startup:
        worst, label = max(
            (timings.by_task[t]["startup_ms"], r.label)
            for r in active
            for t in r.task_ids
            if "startup_ms" in timings.by_task.get(t, {})
        )
        lines[-1] += f"   ·   max *{_duration(worst)}* ({label})"

    table = _table(results, timings, baselines)
    legend = "Phases in ms, median per test. Start includes queue and image load. — = unavailable."
    medians = []
    for key, label in (
        ("scheduling_ms", "Queue"),
        ("image_ms", "Image"),
        ("runtime_ms", "Runtime"),
        ("runner_ms", "Exec"),
    ):
        if values := timings.values(key):
            medians.append(f"{label} {_duration(median(values))}")
    if medians:
        lines.append("Medians   " + "   ·   ".join(medians))
    if baselines:
        baseline = "Δ in total time vs. " + baseline.removeprefix("Baseline · ")
    context = f"{legend}\n{baseline}"
    return {
        "text": "\n".join([*lines, table, context]),
        "blocks": [_section("\n".join(lines)), _section(table), _context(context)],
        "unfurl_links": False,
        "unfurl_media": False,
    }
