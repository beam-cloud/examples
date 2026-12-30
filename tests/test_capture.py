import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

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
