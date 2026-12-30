"""Best-effort S2 lifecycle timings for the tasks launched by one suite run."""

import os
from dataclasses import dataclass, field
from uuid import UUID

import requests

_CONTAINER = {
    # Request-to-running can start at an unrelated whole-second lifecycle
    # timestamp. Queue push and RUNNING are precise, stable boundaries.
    "scheduler_queue_to_running_ms": "startup_ms",
    "scheduler_queue_to_worker_receive_ms": "scheduling_ms",
    "image_ms": "image_ms",
    "runtime_ms": "runtime_ms",
    "mount_ms": "mount_ms",
}
_TASK = {"runner_ms": "runner_ms", "result_ms": "result_ms"}


@dataclass
class Timings:
    by_task: dict[str, dict[str, int]] = field(default_factory=dict)
    resolved_tasks: int = 0
    containers: int = 0

    def values(self, key):
        return [row[key] for row in self.by_task.values() if key in row]


def _request(method, url, headers, **kwargs):
    try:
        response = requests.request(
            method, url, headers=headers, timeout=(3, 10), allow_redirects=False, **kwargs
        )
        if response.status_code != 200:
            return {}
        body = response.json()
    except (requests.RequestException, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def run_url():
    """Link to this schedule invocation, even when it has no successful children."""
    try:
        task = UUID(os.environ["TASK_ID"])
        host = os.environ["BEAM_GATEWAY_HOST"]
        workspace = os.environ["BEAM_WORKSPACE_ID"]
        headers = {"Authorization": f"Bearer {os.environ['BEAM_AUTH_TOKEN']}"}
        data = _request("GET", f"https://{host}/api/v1/task/{workspace}/{task}", headers)
        app = UUID(data["app"]["id"])
        deployment = UUID(data["deployment"]["id"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return f"https://platform.stage.beam.cloud/apps/{app}/deployment/{deployment}/tasks/{task}"


def _rows(method, url, headers, key, **kwargs):
    rows = _request(method, url, headers, **kwargs).get(key)
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict) and not row.get("error")]


def _timings(item, keys):
    summary = item.get("summary")
    if not isinstance(summary, dict):
        return {}
    return {
        keys[key]: value
        for key, value in summary.items()
        if key in keys and type(value) is int and value >= 0
    }


def _id(row, key="id"):
    value = row.get(key) if isinstance(row, dict) else None
    return value if isinstance(value, str) else None


def collect(task_ids: list[str]) -> Timings:
    """Omit missing measurements. Count a shared container's startup only once."""
    workspace = os.getenv("BEAM_WORKSPACE_ID")
    token = os.getenv("BEAM_AUTH_TOKEN")
    host = os.getenv("BEAM_GATEWAY_HOST")
    if not (task_ids and workspace and token and host):
        return Timings()

    headers = {"Authorization": f"Bearer {token}"}
    base = f"https://{host}/api/v1"
    events = f"{base}/events/{workspace}/containers/batch"
    timings = {task_id: {} for task_id in task_ids}
    tasks = _rows(
        "GET",
        f"{base}/task/{workspace}",
        headers,
        "data",
        params={"task_ids": ",".join(timings), "skip_details": "true", "limit": len(timings)},
    )

    # Container startup events can precede task assignment and lack a task ID.
    # Tasks arrive newest first, so the oldest matching task owns the startup.
    owners = {}
    resolved = set()
    for task in tasks:
        task_id = _id(task)
        container, stub = _id(task, "container_id"), _id(task.get("stub"))
        if task_id in timings and container and stub:
            owners[container, stub] = task_id
            resolved.add(task_id)

    def batch(**selection):
        return _rows("POST", events, headers, "items", json={"limit": 1000, **selection})

    if owners:
        targets = [{"container_id": c, "stub_id": s} for c, s in owners]
        for item in batch(targets=targets):
            owner = owners.get((_id(item, "container_id"), _id(item, "stub_id")))
            if owner:
                timings[owner].update(_timings(item, _CONTAINER))

    # Container summaries can include execution times from unrelated tasks.
    for item in batch(task_ids=list(timings)):
        task_id = _id(item, "task_id")
        if task_id in timings:
            timings[task_id].update(_timings(item, _TASK))
    return Timings(
        by_task={task_id: row for task_id, row in timings.items() if row},
        resolved_tasks=len(resolved),
        containers=len(owners),
    )
