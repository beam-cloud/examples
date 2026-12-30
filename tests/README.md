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

## Reading the Slack report

Each example gets its own Slack section with its name, result, total time and number of child tasks. Failures come first, then the slowest passing tests. Failures include a short diagnostic. Skips include a reason. The suite timer stops before collecting metrics or posting to Slack.

Phase times show the median per test. Each measurement includes its unit, either seconds or milliseconds. A dash means the measurement was unavailable. These timings can overlap.

| Phase | Meaning |
| --- | --- |
| Queue | Scheduler queue entry to worker receipt |
| Image | Time spent loading the image |
| Startup | Scheduler queue entry to the container reaching RUNNING, including queueing and image load |
| Execution | Time spent executing the task in the runner |

The runner reads lifecycle events from the workspace API using task IDs returned by each example. Each container counts once for startup, even when calls share it. The summary shows median, nearest-rank p95 and maximum startup times, including the example with the slowest start. The start metric uses `scheduler_queue_to_running_ms` because the first event timestamp can be rounded to whole seconds.

After three passing runs with the same enabled tests, Slack shows changes against the median of up to seven prior passes. Only complete startup samples contribute to startup comparisons. The runner reads up to 30 recent numeric summaries from the private `integration-test-history` volume. Each passing run adds one JSON file.

Slack highlights the two biggest slowdowns by time added. A warning requires both a 30% increase and at least 5 seconds for the suite, 1 second for a test, 100 ms for median startup or 250 ms for p95 startup. Slowdowns and missing telemetry are advisory. Test failures and Slack delivery errors still fail the task.

## Testing the reporter locally

Run the offline tests from the repository root. They mock the network and use temporary history files.

```sh
python -B -m unittest discover -s tests -t . -p 'test_*.py'
```
