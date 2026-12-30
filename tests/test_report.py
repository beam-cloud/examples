import json
import tempfile
import unittest
from pathlib import Path

from tests.metrics import Timings
from tests.report import Result, build


class TestReport(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.history = Path(directory.name)

    def report(self, ms=2500, starts=(100, 200), status="pass", containers=None, **kwargs):
        data = {str(i): {"startup_ms": value, "image_ms": 0} for i, value in enumerate(starts)}
        total = containers or len(data)
        rows = [
            Result("test_task_queue", status, ms, [str(i) for i in range(total)]),
            Result("test_gpu_acceleration", "skip", 0, [], "No GPUs in staging"),
        ]
        payload = build(rows, ms, Timings(data, total, total), directory=self.history, **kwargs)
        payload["text"] = payload["text"].replace("\u00a0", " ")
        return payload

    def test_self_contained_report_with_nearest_rank_tail(self):
        payload = self.report(starts=range(10, 210, 10))
        text = payload["text"]
        self.assertNotIn("https://", json.dumps(payload))
        self.assertNotIn("View run", json.dumps(payload))
        self.assertNotIn("S2", json.dumps(payload))
        self.assertIn("1 skipped", text)
        self.assertIn("test_gpu_acceleration", text)
        self.assertIn("Skipped — No GPUs in staging", text)
        self.assertIn("*Timing*", text)
        self.assertIn("p50 *105 ms*", text)
        self.assertIn("p95 *190 ms*", text)
        self.assertIn("Image 0 ms", text)
        self.assertIn("1/3 passing runs", text)
        self.assertEqual(
            [block["type"] for block in payload["blocks"]],
            ["section", "divider", "section", "section", "context"],
        )
        self.assertFalse(payload["unfurl_links"])
        sample = json.loads(next(self.history.iterdir()).read_text())
        self.assertEqual(sample, {"suite": 2500, "test_task_queue": 2500, "p50": 105, "p95": 190})

    def test_regression_compares_to_prior_median_and_caps_highlights(self):
        for ms in [2500, 30000, 2500]:
            self.assertNotIn("*Slower*", self.report(ms)["text"])
        text = self.report(4000, starts=(400, 600))["text"]
        self.assertIn(":warning:", text)
        self.assertIn("Task queue 2.5 s → *4.0 s*", text)
        self.assertIn("Startup p95 200 ms → *600 ms*", text)
        self.assertIn("+1 more", text)
        self.assertIn("(+60%)", text)
        self.assertIn("median of 3", text)

    def test_small_or_noisy_changes_do_not_alert(self):
        for _ in range(3):
            self.report()
        # 36% slower, but the 900 ms delta is below the one-second noise floor.
        self.assertNotIn("*Slower*", self.report(3400, starts=(150, 300))["text"])
        self.assertIn("(-20%)", self.report(2000)["text"])

    def test_partial_metrics_do_not_bias_percentiles(self):
        for _ in range(3):
            text = self.report(starts=(100,), containers=2)["text"]
            self.assertIn("1/2 starts, partial", text)
        self.assertNotIn("Slower", self.report(starts=(700, 800))["text"])
        self.assertIn("Unavailable", self.report(starts=())["text"])

    def test_excludes_failures_malformed_history_and_different_suites(self):
        for i, value in enumerate(
            ["{", "null", '{"suite":50,"test_other":30}', '{"suite":"bad","test_task_queue":34}']
        ):
            (self.history / f"timing-v2-{i}.json").write_text(value)
        text = self.report(status="fail")["text"]
        self.assertIn(":x:", text)
        self.assertIn(":x:  *test_task_queue*", text)
        self.assertEqual(len(list(self.history.iterdir())), 4)
        self.assertIn("1/3 passing runs", self.report()["text"])

    def test_missing_volume_still_reports(self):
        self.history = self.history / "not-mounted"
        self.assertIn("Timing history unavailable", self.report()["text"])

    def test_only_seven_most_recent_comparable_runs(self):
        for ms in [10000] * 5 + [2500] * 4:
            self.report(ms)
        text = self.report(4000)["text"]
        self.assertIn("median of 7", text)
        self.assertIn("Task queue 2.5 s", text)

    def test_stacked_results_include_timings_units_and_failure_reason(self):
        cases = [
            Result("test_map", "pass", 2400, ["a", "b"]),
            Result("test_custom_image", "fail", 3200, ["c"], "HTTP 503"),
            Result("test_gpu_acceleration", "skip", 0, [], "No GPUs in staging"),
        ]
        timings = Timings(
            {
                "a": {"startup_ms": 180, "scheduling_ms": 8, "image_ms": 0, "runner_ms": 300},
                "b": {"startup_ms": 220, "scheduling_ms": 4, "image_ms": 0, "runner_ms": 200},
                "c": {"startup_ms": 800, "scheduling_ms": 15},
            },
            3,
            3,
        )
        payload = build(cases, 5600, timings, directory=self.history)
        details = [block["text"]["text"] for block in payload["blocks"][2:-1]]
        for detail in details:
            self.assertIn(detail, payload["text"])
        failure, passed, skipped = [line.replace("\u00a0", " ") for line in details]
        self.assertIn(":x:  *test_custom_image*   ·   *3.2 s*", failure)
        self.assertIn("HTTP 503", failure)
        self.assertIn("Startup 800 ms  (queue 15 ms, image —)   ·   Execution —", failure)
        self.assertIn("*test_map*   ·   *2.4 s*   ·   2 tasks", passed)
        self.assertIn("Startup 200 ms  (queue 6 ms, image 0 ms)   ·   Execution 250 ms", passed)
        self.assertIn("Skipped — No GPUs in staging", skipped)
        self.assertIn("max *800\u00a0ms* (custom image)", payload["text"])
        self.assertFalse(list(self.history.iterdir()))

    def test_single_test_block_keeps_units_attached(self):
        case = Result("test_preload_models", "pass", 20773, ["a"])
        timings = Timings(
            {"a": {"startup_ms": 5554, "scheduling_ms": 4887, "image_ms": 30, "runner_ms": 1088}},
            1,
            1,
        )
        text = build([case], 20773, timings, directory=self.history)["blocks"][2]["text"]["text"]
        self.assertIn("*20.8\u00a0s*", text)
        self.assertIn(
            "Startup 5.6\u00a0s  (queue 4.9\u00a0s, image 30\u00a0ms)   ·   Execution 1.1\u00a0s",
            text,
        )

    def test_full_suite_includes_every_result_once_with_deltas(self):
        from tests import light_test

        names = sorted(name for name in vars(light_test) if name.startswith("test_"))
        cases = [Result(name, "pass", 5000, []) for name in names]
        for _ in range(3):
            build(cases, 70000, Timings(), directory=self.history)
        cases[0].ms = 6500
        payload = build(cases, 71500, Timings(), directory=self.history)
        details = [block["text"]["text"] for block in payload["blocks"][2:-1]]
        self.assertEqual(len(details), len(names))
        self.assertIn("+30%", details[0])
        self.assertNotIn("```", payload["text"])
        self.assertLess(len(payload["blocks"]), 50)
        for name in names:
            self.assertEqual(payload["text"].count(name), 1)
