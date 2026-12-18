"""仅在内存中模拟 GitHub 的接收与并发更新。"""
from base64 import b64decode, b64encode
import unittest
from unittest.mock import patch

from arena import protocol, receive, upload


class ReceiveTests(unittest.TestCase):
    def setUp(self):
        rows = [dict(stage="photos", target=t, prediction=t, latency_ms=1, confidence=.9, stable=True)
                for t in protocol.LABELS]
        design = {"model_sha256": "d" * 64, "parameters": 36, "training": None,
                  "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                              "stride": [1, 1], "padding": [0, 0]}]}
        self.report = protocol.make_report("s01", "d" * 64, rows, mode="photos", design=design)
        self.path, self.raw = upload.checked_record(self.report)
        self.event = {"repository": {"full_name": upload.UPSTREAM}, "number": 15,
                      "pull_request": {"user": {"login": "alex"}, "base": {"ref": "main"},
                                       "head": {"sha": "pr-version"}}}
        self.read = patch.object(receive, "read_submission",
                                 return_value=("alex", "pr-version", self.report)).start()
        self.api = patch.object(receive, "_api").start()
        self.addCleanup(patch.stopall)
        self.written = {"content": {"html_url": "receipt"}}
        self.current = {"state": "open", "head": {"sha": "pr-version"}}
        self.old = {"type": "file", "sha": "old-blob", "encoding": "base64",
                    "content": b64encode(b"old").decode(), "html_url": "before"}

    def history(self, number=14, login="alex"):
        return [{"sha": "old-commit", "commit": {"message": f"FinalRPS · 收取作业 #{number} · @{login}"}}]

    def test_collect_one_report_only(self):
        self.api.side_effect = [[], self.written, self.current, {}]
        self.assertIn("receipt", receive.receive(self.event, "bob=S02\nAlex=S01\n"))
        history, write, fetch, close = self.api.call_args_list
        self.assertIn(f"path={self.path}", history.args[0])
        path, body = write.args
        self.assertEqual(path, f"repos/{upload.UPSTREAM}/contents/FinalRPS/results/reports/RPS-S01.md")
        self.assertEqual(write.kwargs, {"method": "PUT"})
        self.assertEqual(set(body), {"content", "message", "branch"})
        self.assertEqual(body["branch"], "main")
        self.assertEqual(body["message"], self.history(15)[0]["commit"]["message"])
        self.assertEqual(b64decode(body["content"]), self.raw)
        self.assertEqual(fetch.args[0], f"repos/{upload.UPSTREAM}/pulls/15")
        self.assertEqual(close.args, (fetch.args[0], {"state": "closed"}))
        self.assertEqual(close.kwargs, {"method": "PATCH"})

    def test_owner_update_uses_exact_previous_blob(self):
        self.api.side_effect = [self.history(login="Alex"), self.old, {"status": "ahead"},
                                self.written, self.current, {}]
        self.assertIn("receipt", receive.receive(self.event, "alex=S01"))
        _, old, comparison, write, _, _ = self.api.call_args_list
        self.assertTrue(old.args[0].endswith("?ref=old-commit"))
        self.assertTrue(comparison.args[0].endswith("/compare/old-commit...pr-version"))
        self.assertEqual(write.args[1]["sha"], "old-blob")
        self.assertEqual(write.kwargs, {"method": "PUT"})

    def test_unknown_or_ambiguous_account_keeps_pr_for_teacher(self):
        for roster in ("", "alex=S02", "bob=S01", "alex2=S01",
                       "alex=s01\nBob=S01", "alex=S01\nAlex=S02"):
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

    def test_wrong_owner_older_pr_and_stale_branch_cannot_overwrite(self):
        for responses in (
            [self.history(login="bob")], [[{"sha": "unknown", "commit": {"message": "manual commit"}}]],
            [self.history(16), self.old], [self.history(15), self.old],
            [self.history(), self.old, {"status": "diverged"}],
        ):
            self.api.side_effect = responses
            with self.subTest(responses=responses), self.assertRaises(ValueError):
                receive.receive(self.event, "alex=S01")
        self.assertTrue(all(len(call.args) == 1 for call in self.api.call_args_list))

    def test_same_report_retry_does_not_rewrite(self):
        self.old["content"] = b64encode(self.raw).decode()
        self.api.side_effect = [self.history(15), self.old, self.current, {}]
        self.assertIn("before", receive.receive(self.event, "alex=S01"))
        self.assertFalse(any(c.kwargs.get("method") == "PUT" for c in self.api.call_args_list))

    def test_conflict_with_newer_submission_prevents_retry_overwrite(self):
        self.api.side_effect = [self.history(), self.old, {"status": "ahead"}, RuntimeError("conflict"),
                                self.history(16), self.old]
        with patch.object(receive, "sleep"), self.assertRaisesRegex(ValueError, "过期"):
            receive.receive(self.event, "alex=S01")
        writes = [c.kwargs["method"] for c in self.api.call_args_list if c.kwargs]
        self.assertEqual(writes, ["PUT"])

    def test_unrelated_conflict_retries_without_closing_changed_pr(self):
        self.api.side_effect = [[], RuntimeError("conflict"), [], self.written,
                                {"state": "open", "head": {"sha": "revised"}}]
        with patch.object(receive, "sleep"):
            receive.receive(self.event, "alex=S01")
        self.assertEqual(self.api.call_count, 5)
        self.assertEqual(self.api.call_args_list[1], self.api.call_args_list[3])
