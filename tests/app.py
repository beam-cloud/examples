import inspect
import json
import os
import time
from importlib.metadata import version
from unittest import SkipTest

from beam import Image, Volume, env, schedule
from slack_sdk.webhook import WebhookClient

from tests import light_test, metrics, report


def runner_image():
    image = Image(python_version="python3.12").add_python_packages(["slack-sdk", "requests"])
    if env.is_local():
        # Match the deploying client without replacing Beam's mounted worker SDK.
        packages = " ".join(f"{name}=={version(name)}" for name in ("beam-client", "beta9"))
        image.add_commands(
            [
                f"python3.12 -m pip install --target /opt/integration-client {packages}",
                "PYTHONPATH=/opt/integration-client python3.12 -m beta9 --version",
            ]
        )
    return image


def run_case(name, test):
    print(f"Running {name}", flush=True)
    before = time.monotonic()
    with light_test.capture_tasks() as task_ids:
        try:
            test()
        except SkipTest as exc:
            status, detail = "skip", str(exc)
        except Exception as exc:
            # Request exceptions can include signed URLs. Only our own errors are safe to print.
            detail = str(exc) if type(exc) in (RuntimeError, AssertionError, TimeoutError) else ""
            status, detail = "fail", f"{type(exc).__name__} {detail}"
        else:
            status, detail = "pass", ""
    ms = round((time.monotonic() - before) * 1000)
    print(f"{status.upper()} {name} ({ms / 1000:.1f}s) {detail}".rstrip(), flush=True)
    return report.Result(name, status, ms, task_ids)


@schedule(
    "0 2,14,19 * * 1-5",
    secrets=[
        "BEAM_WORKSPACE_ID",
        "BEAM_AUTH_TOKEN",
        "BEAM_GATEWAY_HOST",
        "BEAM_API_HOST",
        "SLACK_WEBHOOK_URL",
    ],
    image=runner_image(),
    volumes=[Volume(name="integration-test-history", mount_path=str(report.HISTORY))],
    memory="1Gi",
    retries=0,  # A failed suite should send one report, not repeat all the deployments.
)
def run_tests():
    tests = [
        (name, func)
        for name, func in inspect.getmembers(light_test, inspect.isfunction)
        if name.startswith("test_")
    ]
    if not tests:
        raise RuntimeError("No integration tests found")

    start = time.monotonic()
    results = [run_case(name, test) for name, test in tests]
    elapsed_ms = round((time.monotonic() - start) * 1000)
    failures = [r.name for r in results if r.status == "fail"]
    skipped = sum(r.status == "skip" for r in results)
    executed = len(results) - skipped
    print(
        f"{executed - len(failures)}/{executed} succeeded, {skipped} skipped in {elapsed_ms / 1000:.1f}s",
        flush=True,
    )

    # Collect after the suite so network latency doesn't affect test timings.
    timings = metrics.collect([task for r in results for task in r.task_ids])
    for result in results:
        samples = [timings.by_task.get(task, {}) for task in result.task_ids]
        if samples:
            print(f"S2 {result.name} {json.dumps(samples)}", flush=True)
    message = report.build(results, elapsed_ms, timings, metrics.run_url())
    print(message["text"], flush=True)
    response = WebhookClient(os.environ["SLACK_WEBHOOK_URL"]).send(**message)
    if response.status_code != 200:
        raise RuntimeError(f"Slack report returned HTTP {response.status_code}")
    print("Slack accepted the integration test report", flush=True)
    if failures:
        raise RuntimeError(f"Failed integration tests: {', '.join(failures)}")


if __name__ == "__main__":
    run_tests()
