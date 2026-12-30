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


def _phases(timings):
    # Stage medians can overlap. They aren't components to add up to startup.
    phases = []
    for key, label in (
        ("scheduling_ms", "Scheduling"),
        ("image_ms", "Image"),
        ("runtime_ms", "Runtime"),
        ("runner_ms", "Runner"),
    ):
        if values := timings.values(key):
            phases.append(f"{label} {_duration(median(values))}")

    return phases


def build(results: list[Result], elapsed_ms: int, timings: Timings, url=None, directory=HISTORY):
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
    title = f"{icon}  *Staging integration tests*"
    if url:
        title += f"    <{url}|View run>"
    counts = [f"*{passed} passed*"]
    if failed:
        counts.append(f"*{len(failed)} failed*")
    if skipped:
        counts.append(
            f"{len(skipped)} skipped" + (f" ({skipped[0].label})" if len(skipped) == 1 else "")
        )
    counts.append(f"*{_duration(elapsed_ms)}*" + _change(elapsed_ms, baselines.get("suite")))
    summary = "   ·   ".join(counts)
    lines = [title, summary]
    if failed:
        lines.append("*Failed*   " + ", ".join(r.label for r in failed))
    if changes:
        lines.append("*Slower*   " + "   ·   ".join(changes[:2]))
        if len(changes) > 2:
            lines[-1] += f"   +{len(changes) - 2} more"
    percentiles = [
        f"{key} *{_duration(ms)}*" + _change(ms, baselines.get(key)) for key, ms in startup.items()
    ]
    lines.append("*S2 queue → running*   " + "   ·   ".join([*percentiles, coverage]))
    context = [baseline]
    if phases := _phases(timings):
        context.insert(0, "Medians    " + "   ·   ".join(phases))
    return {
        "text": "\n".join(lines + context),
        "blocks": [_section("\n".join(lines)), _context("\n".join(context))],
        "unfurl_links": False,
        "unfurl_media": False,
    }
