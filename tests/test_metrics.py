import os
import unittest
from unittest.mock import Mock, patch

import requests

from tests.metrics import Timings, collect, run_url


def response(**body):
    return Mock(status_code=200, json=Mock(return_value=body))


@patch.dict(
    os.environ,
    BEAM_WORKSPACE_ID="workspace",
    BEAM_AUTH_TOKEN="token",
    BEAM_GATEWAY_HOST="gateway.example",
)
@patch("tests.metrics.requests.request")
class TestMetrics(unittest.TestCase):
    def test_shared_container_and_out_of_order_results(self, request):
        container = {"container_id": "c", "stub_id": "s"}
        task = {"container_id": "c", "stub": {"id": "s"}}
        startup = {
            "container_request_to_running_ms": 970,
            "scheduler_queue_to_running_ms": 500,
            "scheduler_queue_to_worker_receive_ms": 42,
            "image_ms": 0,
            "mount_ms": 28,
            "runtime_ms": 90,
            "runner_ms": 999,  # Container-wide timing belongs to another task.
            "result_ms": 999,
        }
        request.side_effect = [
            response(
                data=[dict(task, id="second"), dict(task, id="first"), dict(task, id="other")]
            ),
            response(items=[dict(container, task_id="other", summary=startup)]),
            response(
                items=[
                    {"task_id": "first", "summary": {"runner_ms": 7, "result_ms": 2}},
                    {"task_id": "second", "summary": {"runner_ms": 8, "image_ms": 900}},
                    {"task_id": "other", "summary": {"runner_ms": 999}},
                ]
            ),
        ]

        data = collect(["second", "first", "second"])
        self.assertEqual((data.containers, data.resolved_tasks), (1, 2))
        result = data.by_task

        self.assertEqual(
            result["first"],
            {
                "startup_ms": 500,
                "scheduling_ms": 42,
                "image_ms": 0,
                "mount_ms": 28,
                "runtime_ms": 90,
                "runner_ms": 7,
                "result_ms": 2,
            },
        )
        self.assertEqual(result["second"], {"runner_ms": 8})
        self.assertNotIn("other", result)
        lookup, containers, tasks = request.call_args_list
        base = "https://gateway.example/api/v1"
        self.assertEqual(lookup.args, ("GET", f"{base}/task/workspace"))
        self.assertEqual(
            lookup.kwargs["params"],
            {
                "task_ids": "second,first",
                "limit": 2,
                "skip_details": "true",
            },
        )
        self.assertEqual(containers.args, ("POST", f"{base}/events/workspace/containers/batch"))
        self.assertEqual(containers.kwargs["json"], {"targets": [container], "limit": 1000})
        self.assertEqual(tasks.kwargs["json"], {"task_ids": ["second", "first"], "limit": 1000})
        for call in request.call_args_list:
            self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer token")
            self.assertFalse(call.kwargs["allow_redirects"])
            self.assertTrue(call.kwargs["timeout"])

    def test_missing_lookup_preserves_only_valid_task_metrics(self, request):
        request.side_effect = [
            Mock(status_code=503),
            response(
                items=[
                    {"task_id": "a", "summary": {"runner_ms": True, "result_ms": -1}},
                    {"task_id": "b", "summary": {"runner_ms": 0, "result_ms": "12"}},
                    {"task_id": "c", "summary": {"runner_ms": 8}, "error": "no data"},
                    {"task_id": "d", "summary": None},
                    None,
                ]
            ),
        ]
        self.assertEqual(collect(["a", "b", "c", "d"]).by_task, {"b": {"runner_ms": 0}})

    def test_timeout_preserves_startup(self, request):
        request.side_effect = [
            response(data=[{"id": "a", "stub": {"id": "s"}, "container_id": "c"}]),
            response(items=[{"container_id": "c", "stub_id": "s", "summary": {"image_ms": 12}}]),
            requests.Timeout(),
        ]
        self.assertEqual(collect(["a"]).by_task, {"a": {"image_ms": 12}})

    def test_rounded_first_event_does_not_substitute_for_missing_queue_time(self, request):
        request.side_effect = [
            response(data=[{"id": "a", "stub": {"id": "s"}, "container_id": "c"}]),
            response(
                items=[
                    {
                        "container_id": "c",
                        "stub_id": "s",
                        "summary": {"container_request_to_running_ms": 970},
                    }
                ]
            ),
            response(items=[]),
        ]
        self.assertEqual(collect(["a"]).values("startup_ms"), [])

    def test_missing_config_or_tasks_skips_collection(self, request):
        self.assertEqual(collect([]), Timings())
        del os.environ["BEAM_AUTH_TOKEN"]
        self.assertEqual(collect(["a"]).by_task, {})
        request.assert_not_called()

    def test_run_link_requires_valid_ids(self, request):
        task = "00000000-0000-0000-0000-000000000001"
        app = "00000000-0000-0000-0000-000000000002"
        deployment = "00000000-0000-0000-0000-000000000003"
        request.side_effect = [
            response(app={"id": app}, deployment={"id": deployment}),
            response(app={"id": "invalid"}, deployment={"id": deployment}),
        ]
        with patch.dict(os.environ, TASK_ID=task):
            self.assertEqual(
                run_url(),
                f"https://platform.stage.beam.cloud/apps/{app}/deployment/{deployment}/tasks/{task}",
            )
            self.assertIsNone(run_url())
