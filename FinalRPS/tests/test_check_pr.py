"""教师 PR 检查只使用上游只读接口。所有响应均来自内存。"""
from base64 import encodebytes
import unittest
from unittest.mock import patch

from arena import check_pr, fixed, protocol, upload


class CheckPRTests(unittest.TestCase):
    def setUp(self):
        rows = [dict(stage=s, target=t, prediction=t, latency_ms=20, confidence=0.8, stable=True)
                for s in ("normal", "speed") for t in (protocol.LABELS * protocol.ROUNDS)[:protocol.ROUNDS]]
        self.report = protocol.make_report("s42", "a" * 64, rows)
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

    def encode(self, suffix=b"\n"):
        self.item["path"] = self.change["filename"] = (
            f"FinalRPS/results/records/{protocol.digest(self.report)}.json"
        )
        raw = protocol.canonical(self.report) + suffix
        self.item["size"] = self.blob["size"] = len(raw)
        self.blob["content"] = encodebytes(raw).decode("ascii")

    def test_read_only(self):
        self.assertEqual(check_pr.check_pr(42), ("alex", "s42", "head", self.report["score"]["total"]))
        self.assertEqual(self.read.call_count, 5)

    def test_recheck_against_teacher_copy_not_student_pin(self):
        # 学生把图片和摘要一起换掉，即使自己机器上能重算，教师端仍须拒绝。
        labels = [0, 1, 2, 0, 1, 2]
        hidden = fixed._summary("c" * 64, labels, 3, "012012")
        with patch.object(fixed, "load_fixed", return_value=("c" * 64, None, labels, 3)):
            self.report = protocol.make_report("s42", "a" * 64, self.report["rows"], hidden)
            self.encode()
            self.assertEqual(check_pr.check_pr(42)[-1], self.report["score"]["total"])
        with patch.object(fixed, "load_fixed", return_value=("d" * 64, None, labels, 3)):
            with self.assertRaises(ValueError):
                check_pr.check_pr(42)

    def test_refuse_wrong_base_extra_files_symlink_and_oversize(self):
        for obj, key, value in [
            (self.pr["base"], "ref", "other"), (self.pr, "changed_files", 2),
            (self.change, "status", "modified"), (self.change, "filename", "FinalRPS/train.ipynb"),
            (self.item, "mode", "120000"), (self.item, "size", protocol.MAX_BYTES + 1),
            (self.blob, "sha", "other"),
        ]:
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                check_pr.check_pr(42)

    def test_refuse_demo_tampering_and_noncanonical_bytes(self):
        for obj, key, value in [(self.report, "student_id", "DEMO"),
                                (self.report["score"], "total", 0)]:
            with patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                self.encode()
                check_pr.check_pr(42)
        self.encode(suffix=b" \n")
        with self.assertRaisesRegex(ValueError, "格式"):
            check_pr.check_pr(42)

    def test_updated_head_invalidates_review(self):
        with patch.object(check_pr, "_snapshot", side_effect=[
            ("alex", "base", "head"), ("alex", "base", "new-head")
        ]), self.assertRaisesRegex(ValueError, "重新检查"):
            check_pr.check_pr(42)
