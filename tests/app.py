import inspect
import os
import time
from importlib.metadata import version
from unittest import SkipTest

from beam import Image, env, schedule
from slack_sdk.webhook import WebhookClient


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
    memory="1Gi",
    retries=0,  # A failed suite should send one report, not repeat all the deployments.
)
def run_tests():
    from tests import light_test

    tests = [
        (name, func)
        for name, func in inspect.getmembers(light_test, inspect.isfunction)
        if name.startswith("test_")
    ]
    if not tests:
        raise RuntimeError("No integration tests found")

    start = time.monotonic()
    results = []
    failures = []
    skipped = 0
    for name, test in tests:
        print(f"Running {name}", flush=True)
        before = time.monotonic()
        try:
            test()
        except SkipTest as exc:
            skipped += 1
            print(f"SKIP {name} ({exc})", flush=True)
            results.append(f"⏭️ {name} ({exc})")
            continue
        except Exception as exc:
            failures.append(name)
            print(f"FAIL {name} ({type(exc).__name__}) {exc}", flush=True)
            icon = "❌"
        else:
            print(f"PASS {name}", flush=True)
            icon = "✅"
        results.append(f"{icon} {name} ({time.monotonic() - before:.1f}s)")

    executed = len(tests) - skipped
    passed = executed - len(failures)
    summary = f"{passed}/{executed} succeeded, {skipped} skipped in {time.monotonic() - start:.1f}s"
    print(summary, flush=True)
    report = WebhookClient(os.environ["SLACK_WEBHOOK_URL"]).send(
        text="*Integration Tests Results 🥽🔬*\n" + "\n".join(results) + f"\n{summary}"
    )
    if report.status_code != 200:
        raise RuntimeError(f"Slack report returned HTTP {report.status_code}")
    print("Slack accepted the integration test report", flush=True)
    if failures:
        raise RuntimeError(f"Failed integration tests: {', '.join(failures)}")


if __name__ == "__main__":
    run_tests()
