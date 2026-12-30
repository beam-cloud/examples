# Staging integration tests

The workflow deploys `tests/app.py:run_tests` from the repository root so the runner can import `tests.light_test` and run each sibling example. Deploying registers the weekday schedule. The suite runs at 02:00, 14:00, and 19:00 UTC.

## Configuration

GitHub Actions uses `BEAM_INTEGRATION_TEST_TOKEN` to deploy. The runner uses these Beam workspace secrets.

| Name | Purpose |
| --- | --- |
| `BEAM_WORKSPACE_ID` | Staging workspace that owns the test deployments |
| `BEAM_AUTH_TOKEN` | Runtime token for that same workspace |
| `BEAM_GATEWAY_HOST` | `app.stage.beam.cloud` |
| `BEAM_API_HOST` | `api.stage.beam.cloud` |
| `SLACK_WEBHOOK_URL` | Destination for the test report |
| `FOO` | Any nonempty sample value for the secrets example |

The GPU acceleration test is skipped by default. To enable it when staging has GPUs again, set `env={"RUN_GPU_TESTS": "1"}` on the schedule in `tests/app.py` and redeploy. The model preload and task queue examples run on CPU.

## Running the suite

Use a dedicated staging workspace. The examples use the queue `myqueue` and the volumes `weights` and `example-volume`. Avoid overlapping runs. Each endpoint and queue deployment gets a unique name and is removed by ID when its test finishes.

The runner logs each result, sends one Slack report, and fails the task if any test failed. Skipped tests are listed separately and excluded from the pass count.
