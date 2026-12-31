import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import requests
from requests.structures import CaseInsensitiveDict

from tests import light_test as suite


@patch.dict(os.environ, BEAM_AUTH_TOKEN="sample", SLACK_WEBHOOK_URL="private")
class TestTaskCapture(unittest.TestCase):
    @patch.object(suite.subprocess, "run")
    def test_mapped_calls_and_repeated_ids(self, run):
        first, second = str(uuid4()), str(uuid4())
        output = f"Output ID: {uuid4()}\nFunction complete: invalid\n"
        output += "".join(f"Function complete: {i}\n" for i in (first, second, first))
        run.return_value = Mock(returncode=0, stdout="result", stderr=output)
        with suite.capture_tasks() as ids:
            self.assertEqual(suite._run("functions", "app.py"), "result")
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["BETA9_VERBOSE"], "1")
            self.assertNotIn("SLACK_WEBHOOK_URL", env)
        self.assertEqual(ids, [first, second])
        with suite.capture_tasks() as deploy_ids:
            suite._run("endpoints", "-m", "beta9", "deploy")
            self.assertNotIn("BETA9_VERBOSE", run.call_args.kwargs["env"])
        self.assertEqual(deploy_ids, [])

    @patch.object(suite.subprocess, "run")
    def test_failure_keeps_completed_calls_without_leaking_stderr(self, run):
        task = str(uuid4())
        run.return_value = Mock(returncode=1, stderr=f"Function complete: {task}\nError: private")
        with self.assertRaises(RuntimeError) as error:
            with suite.capture_tasks() as ids:
                suite._run("functions", "app.py")
        self.assertNotIn("private", str(error.exception))
        suite._record_task(str(uuid4()))
        self.assertEqual(ids, [task])

    @patch.object(suite.requests, "post")
    def test_endpoint_header_and_queue_response(self, post):
        endpoint, queue = str(uuid4()), str(uuid4())
        post.return_value = Mock(
            status_code=200, headers=CaseInsensitiveDict({"x-task-id": endpoint})
        )
        with suite.capture_tasks() as ids:
            suite._invoke("https://example.com")
            post.return_value.headers = {}
            post.return_value.json.return_value = {"task_id": queue}
            with patch.object(suite, "_deployment"), patch.object(suite.requests, "get") as get:
                get.return_value.json.return_value = {"status": "COMPLETE"}
                suite.test_task_queue()
        self.assertEqual(ids, [endpoint, queue])


class TestSafeFailure(unittest.TestCase):
    def test_http_status_and_timeouts(self):
        response = Mock(status_code=502)
        error = requests.HTTPError("https://example.com/?token=private", response=response)
        self.assertEqual(suite.describe_failure(error), "HTTP 502")
        response.status_code = "private"
        self.assertEqual(suite.describe_failure(error), "HTTP request failed")
        for exc in (requests.Timeout("private"), suite.subprocess.TimeoutExpired("private", 600)):
            self.assertIn("timed out", suite.describe_failure(exc).lower())
            self.assertNotIn("private", suite.describe_failure(exc))

    @patch.dict(os.environ, BEAM_AUTH_TOKEN="sample")
    @patch.object(suite.subprocess, "run")
    def test_cli_reason_uses_fixed_labels(self, run):
        run.return_value = Mock(
            returncode=2, stderr="ModuleNotFoundError: No module named 'private'"
        )
        with self.assertRaises(RuntimeError) as error:
            suite._run("functions", "app.py")
        detail = suite.describe_failure(error.exception)
        self.assertIn("missing dependency", detail)
        self.assertIn("exit 2", detail)
        self.assertNotIn("private", detail)

    def test_checks_do_not_include_actual_output_or_unknown_exception_text(self):
        with (
            patch.object(suite, "_run", return_value="private"),
            self.assertRaises(RuntimeError) as err,
        ):
            suite.test_outputs()
        self.assertEqual(suite.describe_failure(err.exception), "Missing saved output ID")
        for exc in (AssertionError("private"), RuntimeError("private"), KeyError("private")):
            self.assertNotIn("private", suite.describe_failure(exc))

    @patch.dict(os.environ, BEAM_AUTH_TOKEN="sample")
    @patch.object(suite, "_deployment")
    @patch.object(suite, "_invoke", return_value={"task_id": str(uuid4())})
    @patch.object(suite.requests, "get")
    def test_untrusted_queue_status(self, get, invoke, deploy):
        get.return_value.json.return_value = {"status": "private"}
        with self.assertRaises(RuntimeError) as error:
            suite.test_task_queue()
        self.assertEqual(suite.describe_failure(error.exception), "Unexpected queue task status")
