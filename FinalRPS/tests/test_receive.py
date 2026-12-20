"""模拟公开 PR、收取任务和单份最终报告，绝不连接真实仓库。"""
import unittest
from unittest.mock import patch
from arena import receive, upload


class ReceiveTests(unittest.TestCase):
    def setUp(self):
        self.event = {"repository": {"full_name": upload.UPSTREAM}, "number": 15,
                      "pull_request": {"user": {"login": "student"}, "base": {"ref": "main"},
                                       "head": {"sha": "pr-version"}}}
        self.read = patch.object(receive, "read_submission",
                                 return_value=("student", "pr-version", "S01", b"packet")).start()
        self.api = patch.object(receive, "_api").start()
        self.api.return_value = {"state": "open", "head": {"sha": "pr-version"}}
        self.update = patch.object(receive.registry, "update", side_effect=lambda sid, fn: fn(b"before")[1]).start()
        self.publish = patch.object(receive.registry, "publish").start()
        self.accept = patch.object(receive.ledger, "accept").start()
        self.addCleanup(patch.stopall)

    def test_collect_does_not_publish_intermediate_or_log_any_score(self):
        self.accept.return_value = b"after", {"entries": [{"total": 89.99}]}
        response = receive.receive(self.event, b"key")
        self.assertNotIn("89.99", response)
        self.accept.assert_called_once_with(b"before", b"key", "S01", "student", b"packet")
        self.publish.assert_not_called()
        self.assertEqual(self.api.call_args.args[1], {"state": "closed"})

    def test_only_the_top_report_is_published_even_when_retrying_after_a_timeout(self):
        state = {"entries": [{"total": 99, "report": "top"}, {"total": 80, "report": "last"}],
                 "closed_utc": "now"}
        self.accept.side_effect = [(b"saved", state), (None, state)]
        self.publish.side_effect = [RuntimeError("timeout"), None]
        with patch.object(receive, "render_report", side_effect=lambda report: report.encode()) as render:
            with self.assertRaises(RuntimeError):
                receive.receive(self.event, b"key")
            self.api.assert_not_called()
            receive.receive(self.event, b"key")
            self.assertEqual([c.args for c in render.call_args_list], [("top",), ("top",)])
        self.publish.assert_called_with("S01", b"top")

    def test_wrong_source_or_changed_author_or_head_is_rejected(self):
        pull = self.event["pull_request"]
        for obj, k, bad in ((self.event["repository"], "full_name", "unknown/unknown"),
                            (pull["base"], "ref", "development"), (pull["user"], "login", "other"),
                            (pull["head"], "sha", "new")):
            with patch.dict(obj, {k: bad}), self.assertRaises(ValueError):
                receive.receive(self.event, b"key")
        self.update.assert_not_called()
        self.publish.assert_not_called()

    def test_bad_code_or_payload_cannot_publish_or_close(self):
        self.accept.side_effect = ValueError("错误")
        with self.assertRaises(ValueError):
            receive.receive(self.event, b"key")
        self.api.assert_not_called()
        self.publish.assert_not_called()

    def test_never_close_changed_pr(self):
        self.accept.return_value = None, {"entries": []}
        self.api.return_value["head"]["sha"] = "different"
        receive.receive(self.event, b"key")
        self.assertEqual(self.api.call_count, 1)
        self.assertEqual(len(self.api.call_args.args), 1)
