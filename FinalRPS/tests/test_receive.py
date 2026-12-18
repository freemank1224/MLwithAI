"""在隔离的模拟 GitHub API 上检查收取逻辑。"""
from base64 import b64decode, b64encode
import unittest
from unittest.mock import patch

from arena import protocol, receive, upload


class ReceiveTests(unittest.TestCase):
    def setUp(self):
        rows = [dict(stage="photos", target=t, prediction=t, latency_ms=1, confidence=.9, stable=True)
                for t in protocol.LABELS]
        self.report = protocol.make_report("S01", "d" * 64, rows, mode="photos")
        self.event = {"repository": {"full_name": upload.UPSTREAM}, "number": 15,
                      "pull_request": {"user": {"login": "alex"}, "base": {"ref": "main"},
                                       "head": {"sha": "pr-version"}}}
        self.read = patch.object(receive, "read_submission",
                                 return_value=("alex", "pr-version", self.report)).start()
        self.api = patch.object(receive, "_api").start()
        self.addCleanup(patch.stopall)

    def test_collect_one_report_only(self):
        self.api.side_effect = [{"content": {"html_url": "receipt"}},
                                {"state": "open", "head": {"sha": "pr-version"}}, {}]
        self.assertIn("receipt", receive.receive(self.event, "bob=S02\nAlex=S01\n"))
        write, fetch, close = self.api.call_args_list
        path, body = write.args
        self.assertEqual(path, f"repos/{upload.UPSTREAM}/contents/{upload.RECORDS}{protocol.digest(self.report)}.json")
        self.assertEqual(write.kwargs, {"method": "PUT"})
        self.assertEqual(set(body), {"content", "message", "branch"})
        self.assertEqual(body["branch"], "main")
        self.assertEqual(b64decode(body["content"]), protocol.canonical(self.report) + b"\n")
        self.assertEqual(fetch.args[0], f"repos/{upload.UPSTREAM}/pulls/15")
        self.assertEqual(close.args, (fetch.args[0], {"state": "closed"}))
        self.assertEqual(close.kwargs, {"method": "PATCH"})

    def test_unknown_or_mismatched_account_does_not_write(self):
        for roster in ("", "alex=S02", "bob=S01", "alex2=S01"):
            self.assertIn("等待", receive.receive(self.event, roster))
        self.api.assert_not_called()

    def test_wrong_source_or_changed_head_does_not_write(self):
        self.event["pull_request"]["head"]["sha"] = "old"
        with self.assertRaises(ValueError):
            receive.receive(self.event, "alex=S01")
        self.event["repository"]["full_name"] = "other/MLwithAI"
        with self.assertRaises(ValueError):
            receive.receive(self.event, "alex=S01")
        self.api.assert_not_called()

    def test_invalid_score_rejected_even_for_registered_student(self):
        self.report["score"]["total"] = 100
        with self.assertRaises(ValueError):
            receive.receive(self.event, "alex=S01")
        self.api.assert_not_called()

    def test_idempotent_retry_and_no_overwrite(self):
        raw = protocol.canonical(self.report) + b"\n"
        for content in (raw, b"other"):
            self.api.side_effect = [RuntimeError("already exists"), {
                "type": "file", "content": b64encode(content).decode(), "html_url": "receipt"}]
            if content == raw:
                self.assertEqual(receive.store_record(self.report, 15), "receipt")
            else:
                with self.assertRaises(ValueError):
                    receive.store_record(self.report, 15)

    def test_concurrent_write_retries_without_closing_changed_pr(self):
        self.api.side_effect = [RuntimeError("conflict"), upload._NotFound(),
                                {"content": {"html_url": "receipt"}},
                                {"state": "open", "head": {"sha": "revised"}}]
        with patch.object(receive, "sleep"):
            receive.receive(self.event, "alex=S01")
        self.assertEqual(self.api.call_count, 4)
        self.assertEqual(self.api.call_args_list[0], self.api.call_args_list[2])
