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
from unittest import SkipTest
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import requests

EXAMPLES = Path(__file__).resolve().parents[1]
GATEWAY_HOST = os.getenv("BEAM_GATEWAY_HOST", "app.stage.beam.cloud")
API_HOST = os.getenv("BEAM_API_HOST", "api.stage.beam.cloud")
_task_ids: ContextVar[list[str] | None] = ContextVar("task_ids", default=None)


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
        # CLI output can include signed URLs or credentials. Only report the error class.
        errors = re.findall(r"\b\w+(?:Error|Exception):", result.stderr)
        reason = errors[-1].rstrip(":") if errors else "command failed"
        missing = re.search(r"No module named '([\w.]+)'", result.stderr)
        if missing:
            reason = f"missing module {missing[1]}"
        raise RuntimeError(f"{directory}: {reason} (exit {result.returncode})")
    return result.stdout


def _headers():
    return {"Authorization": f"Bearer {os.environ['BEAM_AUTH_TOKEN']}"}


@contextmanager
def _deployment(directory, handler):
    workspace = os.environ["BEAM_WORKSPACE_ID"]
    name = f"it-{directory.replace('_', '-')}-{uuid4().hex[:10]}"
    output = _run(directory, "-m", "beta9", "deploy", f"app.py:{handler}", "--name", name, "--json")
    deployment = json.loads(output)
    assert deployment["deployment_name"] == name, "Unexpected deployment name"
    deployment_id = UUID(deployment["deployment_id"])
    try:
        url = deployment["invoke_url"]
        target = urlsplit(url)
        if target.scheme != "https" or target.hostname != GATEWAY_HOST:
            raise ValueError("Unexpected invocation host")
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
    assert response.status_code == 200, f"Invocation returned HTTP {response.status_code}"
    return response.json()


def test_quickstart():
    with _deployment("quickstart", "predict") as url:
        assert _invoke(url)["result"] == 256**2


def test_custom_image():
    with _deployment("custom_images", "handler") as url:
        assert _invoke(url)["torch_version"]


def test_gpu_acceleration():
    if os.getenv("RUN_GPU_TESTS") != "1":
        raise SkipTest("GPU tests disabled on staging")
    with _deployment("gpu_acceleration", "handler") as url:
        assert "This container has a GPU attached" in _invoke(url)


def test_using_secrets():
    assert "Secret loaded" in _run("secrets", "app.py")


def test_creating_endpoint():
    with _deployment("endpoints", "multiply") as url:
        assert _invoke(url, x=2)["result"] == 4


def test_keep_warm():
    with _deployment("keep_warm", "handler") as url:
        assert _invoke(url) == "warm"


def test_preload_models():
    with _deployment("preload_models", "predict") as url:
        assert _invoke(url, prompt="Hello, world!")["prediction"]


def test_task_queue():
    with _deployment("task_queues", "multiply") as url:
        task_id = _invoke(url, x=2)["task_id"]
        assert task_id, "No task ID returned"
        _record_task(task_id)
        deadline = time.monotonic() + 300
        while True:
            response = requests.get(
                f"https://{API_HOST}/v2/task/{task_id}/", headers=_headers(), timeout=(10, 30)
            )
            response.raise_for_status()
            status = response.json()["status"]
            if status not in ("PENDING", "RUNNING", "RETRY"):
                assert status == "COMPLETE", f"Task ended with status {status}"
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Task {task_id} still {status} after 300 seconds")
            time.sleep(5)


def test_task_callbacks():
    output = _run("callbacks", "app.py")
    assert "Received the expected task result" in output, "Callback delivery failed"


def test_running_functions():
    output = _run("functions", "app.py")
    assert "{'sum': 285}" in output
    assert "{'sum': 14}" in output


def test_scaling_out():
    output = _run("scaling_out", "app.py")
    # map yields in completion order and substitutes None for failed calls.
    result = next(line for line in output.splitlines() if line.startswith("result "))
    squares = ast.literal_eval(result.removeprefix("result "))
    assert sorted(squares) == [i**2 for i in range(10)]


def test_sharing_state():
    output = _run("sharing_state", "app.py")
    assert "eli" in output.splitlines()
    assert "daniel" in output.splitlines()


def test_volume_use():
    assert "On the volume!" in _run("volumes", "app.py")


def test_outputs():
    output = _run("outputs", "app.py")
    assert "Output ID:" in output
    assert "Output Exists: True" in output


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__]))
