"""教师 PR 检查只使用上游只读接口。所有响应均来自内存。"""
from base64 import encodebytes
import unittest
from unittest.mock import patch

from arena import check_pr, fixed, protocol, upload

DESIGN = {"model_sha256": "a" * 64, "parameters": 36,
          "training": {"epochs": 1, "best_epoch": 1, "val_accuracy": 1.0,
                       "train_counts": [5] * 3, "val_counts": [1] * 3,
                       "batch_size": 3, "lr": .001, "optimizer": "Adam", "loss": "CrossEntropyLoss"},
          "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                      "stride": [1, 1], "padding": [0, 0]}]}


class CheckPRTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(stage=s, target=t, prediction=t, latency_ms=20, confidence=0.8, stable=True)
                     for s in ("normal", "speed")
                     for t in (protocol.LABELS * protocol.ROUNDS)[:protocol.ROUNDS]]
        self.report = protocol.make_report("s42", "a" * 64, self.rows, design=DESIGN)
        self.pr = {"state": "open", "user": {"login": "alex"}, "changed_files": 1,
                   "base": {"ref": upload.BASE, "sha": "base", "repo": {"full_name": upload.UPSTREAM}},
                   "head": {"sha": "head"}}
        self.change = {"status": "added", "sha": "blob"}
        self.item = {"type": "blob", "mode": "100644", "sha": "blob"}
        self.blob = {"sha": "blob", "encoding": "base64"}
        self.encode()
        prefix = f"repos/{upload.UPSTREAM}"
        self.api = {
            f"{prefix}/pulls/42": self.pr,
            f"{prefix}/compare/base...head": {
                "files": [self.change],
                "commits": [{"sha": "head", "commit": {"tree": {"sha": "tree"}}}],
            },
            f"{prefix}/git/trees/tree?recursive=1": {"tree": [self.item], "truncated": False},
            f"{prefix}/git/blobs/blob": self.blob,
        }
        mock = patch.object(check_pr, "_api", side_effect=self.api.__getitem__)
        self.read = mock.start()
        self.addCleanup(mock.stop)

    def encode(self, raw=None):
        path, expected = upload.checked_record(self.report)
        if raw is None:
            raw = expected
        self.item["path"] = self.change["filename"] = path
        self.item["size"] = self.blob["size"] = len(raw)
        self.blob["content"] = encodebytes(raw).decode("ascii")

    def test_accept_addition_and_update_in_place(self):
        self.assertEqual(self.item["path"], "FinalRPS/results/reports/RPS-S42.md")
        for status in ("added", "modified"):
            self.change["status"] = status
            self.assertEqual(check_pr.check_pr(42), ("alex", "s42", "head", self.report["score"]["total"]))
        self.assertTrue(all(len(call.args) == 1 for call in self.read.call_args_list))

    def test_recheck_against_teacher_copy_not_student_pin(self):
        labels = [0, 1, 2, 0, 1, 2]
        hidden = fixed._summary("c" * 64, labels, 3, "012012")
        with patch.object(fixed, "load_fixed", return_value=("c" * 64, None, labels, 3)):
            self.report = protocol.make_report("s42", "a" * 64, self.rows, hidden, design=DESIGN)
            self.encode()
            self.assertEqual(check_pr.check_pr(42)[-1], self.report["score"]["total"])
        with patch.object(fixed, "load_fixed", return_value=("d" * 64, None, labels, 3)):
            with self.assertRaises(ValueError):
                check_pr.check_pr(42)

    def test_refuse_wrong_base_extra_files_rename_symlink_and_oversize(self):
        for obj, key, value in [
            (self.pr["base"], "ref", "other"), (self.pr, "changed_files", 2),
            (self.change, "status", "renamed"), (self.change, "status", "removed"),
            (self.change, "previous_filename", "old.md"), (self.change, "filename", "FinalRPS/train.ipynb"),
            (self.item, "mode", "120000"), (self.item, "size", protocol.MAX_BYTES + 1),
            (self.blob, "sha", "other"),
        ]:
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                check_pr.check_pr(42)

    def test_refuse_unrelated_id_or_noncanonical_path(self):
        for name in ("RPS-S99.md", "RPS-s42.md", "RPS-S42.json", "../RPS-S42.md"):
            path = upload.RECORDS + name
            self.item["path"] = self.change["filename"] = path
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_pr.check_pr(42)

    def test_refuse_arbitrary_markdown_and_recheck_parsed_values(self):
        _, raw = upload.checked_record(self.report)
        for bad in (b"# not a report", raw + b"\nextra markdown", raw + b" "):
            self.encode(bad)
            with self.assertRaises(ValueError):
                check_pr.check_pr(42)
        self.encode()
        for obj, field, value in [(self.report, "student_id", "DEMO"), (self.report, "design", None),
                                  (self.report["score"], "total", 0)]:
            with patch.dict(obj, {field: value}), patch.object(check_pr, "parse_report", return_value=self.report):
                with self.assertRaises(ValueError):
                    check_pr.check_pr(42)

    def test_another_submission_can_advance_main_during_review(self):
        with patch.object(check_pr, "_snapshot", side_effect=[
            ("alex", "base", "head"), ("alex", "new-base", "head")
        ]):
            self.assertEqual(check_pr.check_pr(42)[:3], ("alex", "s42", "head"))

    def test_updated_head_invalidates_review(self):
        with patch.object(check_pr, "_snapshot", side_effect=[
            ("alex", "base", "head"), ("alex", "base", "new-head")
        ]), self.assertRaisesRegex(ValueError, "重新检查"):
            check_pr.check_pr(42)
