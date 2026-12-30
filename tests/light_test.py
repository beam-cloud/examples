import ast
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import LiteralString
from unittest import SkipTest
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import requests

EXAMPLES = Path(__file__).resolve().parents[1]
GATEWAY_HOST = os.getenv("BEAM_GATEWAY_HOST", "app.stage.beam.cloud")
API_HOST = os.getenv("BEAM_API_HOST", "api.stage.beam.cloud")
_task_ids: ContextVar[list[str] | None] = ContextVar("task_ids", default=None)


class _Failure(RuntimeError):
    """A runner-authored diagnostic safe for Slack."""


def _check(condition, message: LiteralString):
    # Always run the check, even with -O. Never include the actual response.
    if not condition:
        raise _Failure(message)


def describe_failure(exc: Exception) -> str:
    """Keep arbitrary exception text, URLs and subprocess output out of reports."""
    if isinstance(exc, _Failure):
        return str(exc)
    if isinstance(exc, subprocess.TimeoutExpired):
        return "Example or deployment timed out after 10 minutes"
    if isinstance(exc, (requests.Timeout, TimeoutError)):
        return "Timed out waiting for a response"
    if isinstance(exc, (json.JSONDecodeError, requests.exceptions.JSONDecodeError)):
        return "Expected a JSON response"
    if isinstance(exc, requests.ConnectionError):
        return "Could not connect to the staging service"
    if isinstance(exc, requests.RequestException):
        code = getattr(exc.response, "status_code", None)
        return f"HTTP {code}" if type(code) is int and 100 <= code <= 599 else "HTTP request failed"
    if isinstance(exc, KeyError):
        return "Missing required configuration or response field"
    if isinstance(exc, AssertionError):
        return "Example output did not match expectations"
    if type(exc) in (ValueError, TypeError, RuntimeError, FileNotFoundError):
        return f"Unexpected {type(exc).__name__} while running the example"
    return "Unexpected runner error"


@contextmanager
def capture_tasks():
    """Collect only the task IDs returned by this test, including mapped calls."""
    ids = []
    token = _task_ids.set(ids)
    try:
        yield ids
    finally:
        _task_ids.reset(token)


def _record_task(value):
    ids = _task_ids.get()
    if ids is None or not isinstance(value, str):
        return
    try:
        task_id = str(UUID(value))
    except ValueError:
        return
    if task_id not in ids:
        ids.append(task_id)


def _run(directory, *args):
    # The scheduled container runs the worker SDK. Its children are SDK clients.
    env = os.environ.copy()
    for key in ("CONTAINER_ID", "BETA9_IMPORTING_USER_CODE", "SLACK_WEBHOOK_URL", "BETA9_VERBOSE"):
        env.pop(key, None)
    # The SDK writes a completion line to stderr for each remote function.
    if _task_ids.get() is not None and args == ("app.py",):
        env["BETA9_VERBOSE"] = "1"
    env.update(
        PYTHONPATH="/opt/integration-client",
        CONFIG_PATH="/tmp/integration-test-config.ini",
        BETA9_TOKEN=env.pop("BEAM_AUTH_TOKEN"),
        BETA9_GATEWAY_HOST="gateway.stage.beam.cloud",
        BETA9_GATEWAY_PORT="443",
        BETA9_API_URL=f"https://{GATEWAY_HOST}",
    )
    result = subprocess.run(
        [sys.executable, *args],
        cwd=EXAMPLES / directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if "BETA9_VERBOSE" in env:
        for task_id in re.findall(r"Function complete: ([\da-fA-F-]{36})\b", result.stderr):
            _record_task(task_id)
    if result.returncode:
        step = "Deployment" if "deploy" in args else "Example"
        reasons = {
            "ModuleNotFoundError": "missing dependency",
            "NoCapacityError": "no compute capacity",
            "RemoteExecutionError": "remote execution failed",
            "TimeoutError": "timed out",
            "PermissionError": "permission denied",
            "ConnectionError": "connection failed",
        }
        detail = next((f" · {v}" for k, v in reasons.items() if k in result.stderr), "")
        raise _Failure(f"{step} failed (exit {result.returncode}){detail}")
    return result.stdout


def _headers():
    return {"Authorization": f"Bearer {os.environ['BEAM_AUTH_TOKEN']}"}


@contextmanager
def _deployment(directory, handler):
    workspace = os.environ["BEAM_WORKSPACE_ID"]
    name = f"it-{directory.replace('_', '-')}-{uuid4().hex[:10]}"
    output = _run(directory, "-m", "beta9", "deploy", f"app.py:{handler}", "--name", name, "--json")
    deployment = json.loads(output)
    _check(deployment["deployment_name"] == name, "Unexpected deployment name")
    deployment_id = UUID(deployment["deployment_id"])
    try:
        url = deployment["invoke_url"]
        target = urlsplit(url)
        if target.scheme != "https" or target.hostname != GATEWAY_HOST:
            raise _Failure("Unexpected invocation host")
        yield url
    finally:
        # Only delete the deployment returned by this call, even on a failed assertion.
        response = requests.delete(
            f"https://{GATEWAY_HOST}/api/v1/deployment/{workspace}/{deployment_id}",
            headers=_headers(),
            timeout=(10, 30),
        )
        response.raise_for_status()


def _invoke(url, **payload):
    response = requests.post(
        url, headers=_headers(), json=payload, timeout=(10, 300), allow_redirects=False
    )
    _record_task(response.headers.get("X-Task-Id"))
    if response.status_code != 200:
        raise requests.HTTPError(response=response)
    return response.json()


def test_quickstart():
    with _deployment("quickstart", "predict") as url:
        _check(_invoke(url)["result"] == 256**2, "Quickstart did not return 256 squared")


def test_custom_image():
    with _deployment("custom_images", "handler") as url:
        _check(_invoke(url)["torch_version"], "Custom image reported no PyTorch version")


def test_gpu_acceleration():
    if os.getenv("RUN_GPU_TESTS") != "1":
        raise SkipTest("No GPUs in staging")
    with _deployment("gpu_acceleration", "handler") as url:
        _check("This container has a GPU attached" in _invoke(url), "No GPU detected")


def test_using_secrets():
    _check("Secret loaded" in _run("secrets", "app.py"), "Secret injection was not confirmed")


def test_creating_endpoint():
    with _deployment("endpoints", "multiply") as url:
        _check(_invoke(url, x=2)["result"] == 4, "Endpoint did not double its input")


def test_keep_warm():
    with _deployment("keep_warm", "handler") as url:
        _check(_invoke(url) == "warm", "Endpoint did not return the warm marker")


def test_preload_models():
    with _deployment("preload_models", "predict") as url:
        _check(_invoke(url, prompt="Hello, world!")["prediction"], "Model returned no prediction")


def test_task_queue():
    with _deployment("task_queues", "multiply") as url:
        task_id = _invoke(url, x=2).get("task_id")
        _check(isinstance(task_id, str) and task_id, "Queue did not return a task ID")
        try:
            task_id = str(UUID(task_id))
        except ValueError:
            raise _Failure("Queue returned an invalid task ID") from None
        _record_task(task_id)
        deadline = time.monotonic() + 300
        while True:
            response = requests.get(
                f"https://{API_HOST}/v2/task/{task_id}/", headers=_headers(), timeout=(10, 30)
            )
            response.raise_for_status()
            status = response.json()["status"]
            if status == "COMPLETE":
                return
            if status in ("ERROR", "CANCELLED", "EXPIRED", "TIMEOUT"):
                raise _Failure(f"Queued task ended with status {status}")
            _check(status in ("PENDING", "RUNNING", "RETRY"), "Unexpected queue task status")
            if time.monotonic() >= deadline:
                raise _Failure("Queued task did not complete within 5 minutes")
            time.sleep(5)


def test_task_callbacks():
    output = _run("callbacks", "app.py")
    _check("Received the expected task result" in output, "Callback delivery failed")


def test_running_functions():
    output = _run("functions", "app.py")
    _check("{'sum': 285}" in output, "Function output missing expected sum of 285")
    _check("{'sum': 14}" in output, "Mapped output missing expected sum of 14")


def test_scaling_out():
    output = _run("scaling_out", "app.py")
    # map yields in completion order and substitutes None for failed calls.
    result = next((line for line in output.splitlines() if line.startswith("result ")), "")
    _check(result, "Mapped functions returned no results")
    squares = ast.literal_eval(result.removeprefix("result "))
    _check(None not in squares, "At least one mapped function failed")
    _check(sorted(squares) == [i**2 for i in range(10)], "Expected squares of 0 through 9")


def test_sharing_state():
    output = _run("sharing_state", "app.py")
    _check("eli" in output.splitlines(), "Local queue read failed")
    _check("daniel" in output.splitlines(), "Remote queue read failed")


def test_volume_use():
    _check("On the volume!" in _run("volumes", "app.py"), "Volume read did not match write")


def test_outputs():
    output = _run("outputs", "app.py")
    _check("Output ID:" in output, "Missing saved output ID")
    _check("Output Exists: True" in output, "Saved output could not be found")


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__]))
