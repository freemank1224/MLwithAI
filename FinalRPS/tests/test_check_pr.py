"""只使用上游只读接口检查加密 PR，所有响应均来自内存。"""
from base64 import encodebytes, urlsafe_b64encode
import unittest
from unittest.mock import patch

from arena import check_pr, upload


PACKET = b"RPS4." + b"c" * 64 + b"." + urlsafe_b64encode(bytes([128]) + bytes(88)) + b"\n"


class CheckPRTests(unittest.TestCase):
    def setUp(self):
        self.pr = {"state": "open", "user": {"login": "alex"}, "changed_files": 1,
                   "base": {"ref": upload.BASE, "sha": "base", "repo": {"full_name": upload.UPSTREAM}},
                   "head": {"sha": "head"}}
        self.change = {"status": "added", "sha": "blob", "filename": "FinalRPS/inbox/RPS-S42.md"}
        self.item = {"type": "blob", "mode": "100644", "sha": "blob", "path": self.change["filename"]}
        self.blob = {"sha": "blob", "encoding": "base64"}
        self.encode(PACKET)
        prefix = f"repos/{upload.UPSTREAM}"
        self.diff = {"files": [self.change],
                     "commits": [{"sha": "head", "commit": {"tree": {"sha": "tree"}}}]}
        self.tree = {"tree": [self.item], "truncated": False}
        self.api = {
            f"{prefix}/pulls/42": self.pr,
            f"{prefix}/compare/base...head": self.diff,
            f"{prefix}/git/trees/tree?recursive=1": self.tree,
            f"{prefix}/git/blobs/blob": self.blob,
        }
        mock = patch.object(check_pr, "_api", side_effect=self.api.__getitem__)
        self.read = mock.start()
        self.addCleanup(mock.stop)

    def encode(self, raw):
        self.item["size"] = self.blob["size"] = len(raw)
        self.blob["content"] = encodebytes(raw).decode("ascii")

    def test_reads_only_packet_and_identity(self):
        self.assertEqual(check_pr.read_submission(42), ("alex", "head", "S42", PACKET))
        self.assertTrue(all(len(call.args) == 1 for call in self.read.call_args_list))

    def test_invalid_number_rejected_before_read(self):
        for invalid in (0, -1, False, "42"):
            with self.subTest(number=invalid), self.assertRaises(ValueError):
                check_pr.read_submission(invalid)
        self.read.assert_not_called()

    def test_refuse_wrong_base_extra_files_replacement_rename_symlink_and_oversize(self):
        for obj, key, value in [
            (self.pr["base"], "ref", "other"), (self.pr, "changed_files", 2),
            (self.pr, "state", "closed"), (self.pr["base"]["repo"], "full_name", "other/project"),
            (self.diff, "files", [self.change, self.change]), (self.diff["commits"][0], "sha", "other"),
            (self.change, "status", "renamed"), (self.change, "status", "removed"),
            (self.change, "status", "modified"), (self.change, "previous_filename", "old.md"),
            (self.change, "filename", "FinalRPS/train.ipynb"), (self.tree, "truncated", True),
            (self.item, "mode", "120000"), (self.item, "size", upload.MAX_PACKET + 1),
            (self.item, "sha", "other"), (self.blob, "sha", "other"),
            (self.blob, "size", 0), (self.blob, "encoding", "text"), (self.blob, "content", ""),
        ]:
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                check_pr.read_submission(42)

    def test_refuse_report_directory_or_noncanonical_path(self):
        for name in (upload.RECORDS + "RPS-S42.md", upload.INBOX + "RPS-s42.md",
                     upload.INBOX + "RPS-DEMO.md", upload.INBOX + "RPS-S42.json",
                     upload.INBOX + "../RPS-S42.md"):
            self.item["path"] = self.change["filename"] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_pr.read_submission(42)

    def test_refuse_plaintext_malformed_packet_and_extra_markdown(self):
        for bad in (b"# CNN\n", b'{"score": 100}', b"RPS4.abc\n",
                    PACKET + b"\nextra markdown", PACKET + b" ", PACKET * 2):
            self.encode(bad)
            with self.assertRaises(ValueError):
                check_pr.read_submission(42)

    def test_another_submission_can_advance_main_during_review(self):
        with patch.object(check_pr, "_snapshot", side_effect=[
            ("alex", "base", "head"), ("alex", "new-base", "head")
        ]):
            self.assertEqual(check_pr.read_submission(42), ("alex", "head", "S42", PACKET))

    def test_updated_head_or_author_invalidates_review(self):
        for current in (("alex", "base", "new-head"), ("other", "base", "head")):
            with patch.object(check_pr, "_snapshot", side_effect=[
                ("alex", "base", "head"), current
            ]), self.assertRaisesRegex(ValueError, "重新检查"):
                check_pr.read_submission(42)
