"""用内存模拟 gh，检查只上传加密载荷且可以重试。"""
from base64 import urlsafe_b64encode
from hashlib import sha256
import json
import subprocess
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from arena import upload


UPSTREAM = f"repos/{upload.UPSTREAM}"
FORK = f"repos/student/{upload.UPSTREAM.split('/')[1]}"
PR_URL = "https://example.invalid/pull/42"
# 只模拟外层结构。投递层不持有密钥。
PREFIX = b"RPS4." + b"b" * 64 + b"."
TOKEN = urlsafe_b64encode(bytes([128]) + bytes(72))
PACKET = PREFIX + TOKEN + b"\n"
TAG = sha256(PACKET).hexdigest()[:24]


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(subprocess, "Popen", side_effect=AssertionError("不应启动真实子进程")).start()
        self.gh = patch.object(subprocess, "run", side_effect=self.fake_github).start()
        self.sleep = patch.object(upload, "sleep").start()
        self.errors = {}
        self.parent = upload.UPSTREAM
        self.pulls = []
        self.posts = {}

    def fake_github(self, cmd, *, input, **kwargs):
        self.assertEqual(cmd[:4], ["gh", "api", "--hostname", "github.com"])
        route = urlsplit(cmd[4])
        if input:
            self.assertEqual(cmd[5:], ["--method", "POST", "--input", "-"])
            self.posts[route.path] = json.loads(input)
        if self.errors.get(route.path):
            code = self.errors[route.path].pop(0)
            return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=f"gh: error (HTTP {code})".encode())
        if route.query:
            self.assertEqual(route.path, f"{UPSTREAM}/pulls")
            self.query = parse_qs(route.query)
            data = self.pulls
        elif route.path.startswith(f"{FORK}/git/matching-refs/heads/"):
            data = []
        else:
            data = {
                "user": {"login": "Student"},
                FORK: {"parent": {"full_name": self.parent}},
                f"{UPSTREAM}/forks": {"full_name": FORK.removeprefix("repos/")},
                f"{FORK}/branches/main": {"name": "main"},
                f"{UPSTREAM}/commits/main": {"sha": "main-sha", "commit": {"tree": {"sha": "base-tree"}}},
                f"{FORK}/git/trees": {"sha": "new-tree"},
                f"{FORK}/git/commits": {"sha": "new-commit"},
                f"{FORK}/git/refs": {},
                f"{UPSTREAM}/pulls": {"html_url": PR_URL},
            }[route.path]
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(data).encode())

    def send(self):
        return upload.upload_packet("s007", PACKET, "student")

    def test_auto_pr_contains_only_packet_no_scores_or_identity_in_metadata(self):
        self.assertEqual(self.send(), PR_URL)
        self.assertEqual(self.posts[f"{FORK}/git/trees"], {
            "base_tree": "base-tree",
            "tree": [{"path": "FinalRPS/inbox/RPS-S007.md", "mode": "100644",
                      "type": "blob", "content": PACKET.decode()}],
        })
        commit = self.posts[f"{FORK}/git/commits"]
        self.assertEqual(commit["parents"], ["main-sha"])
        ref = self.posts[f"{FORK}/git/refs"]
        self.assertEqual(ref, {"ref": f"refs/heads/codex/rps-{TAG}", "sha": "new-commit"})
        pr = self.posts[f"{UPSTREAM}/pulls"]
        self.assertEqual(pr["head"], f"student:codex/rps-{TAG}")
        self.assertEqual(self.query, {"head": [pr["head"]], "base": ["main"], "state": ["all"]})
        self.assertEqual(pr["base"], "main")
        self.assertTrue(pr["draft"])
        self.assertEqual(pr["title"], commit["message"])
        self.assertIn(TAG, pr["title"])
        for forbidden in ("S007", "s007", "分", TOKEN.decode(), PREFIX.decode()):
            self.assertNotIn(forbidden, pr["title"] + pr["body"])
        self.assertEqual(len(self.posts), 4)

    def test_refuse_wrong_login_or_invalid_path(self):
        with self.assertRaises(ValueError):
            upload.upload_packet("S007", PACKET, "somebody-else")
        self.assertEqual(self.gh.call_count, 1)
        self.assertFalse(self.posts)
        self.gh.reset_mock()
        for student, login in (("s007", "student/other"), ("../other", "student"), ("Demo", "student")):
            with self.subTest(student=student, login=login), self.assertRaises(ValueError):
                upload.upload_packet(student, PACKET, login)
        self.gh.assert_not_called()

    def test_reject_plaintext_noncanonical_fernet_and_extra_content_before_network(self):
        for raw in (None, {}, PACKET.decode(), b"# CNN\n", b'{"score": 100}',
                    PACKET.replace(b"RPS4", b"RPS3"), PACKET.replace(b"b" * 64, b"z" * 64),
                    PACKET.replace(b"b" * 64, b"b" * 63), PACKET.strip(),
                    PACKET + b"\n", PACKET + b"notes\n", PACKET + PACKET,
                    PREFIX + b"A" * 400 + b"\n", PREFIX + TOKEN[:-1] + b"\n",
                    PREFIX + urlsafe_b64encode(bytes([128]) + bytes(73)) + b"\n",
                    PREFIX + b"A" * upload.MAX_PACKET + b"\n"):
            with self.subTest(length=len(raw) if raw else 0), self.assertRaises(ValueError):
                upload.upload_packet("S007", raw, "student")
        self.gh.assert_not_called()

    def test_first_upload_creates_fork_once_and_waits_for_main(self):
        self.errors = {FORK: [404, 404], f"{FORK}/branches/main": [404]}
        self.assertEqual(self.send(), PR_URL)
        self.assertEqual(self.posts[f"{UPSTREAM}/forks"], {"default_branch_only": True})
        routes = [call.args[0][4] for call in self.gh.call_args_list]
        self.assertEqual(routes.count(f"{UPSTREAM}/forks"), 1)
        self.assertEqual(routes.count(f"{FORK}/branches/main"), 2)

    def test_slow_fork_retries_with_same_packet(self):
        self.errors[FORK] = [404] * 10
        with self.assertRaises(RuntimeError):
            self.send()
        self.assertEqual(list(self.posts), [f"{UPSTREAM}/forks"])
        self.errors.clear()
        self.assertEqual(self.send(), PR_URL)
        entry, = self.posts[f"{FORK}/git/trees"]["tree"]
        self.assertEqual(entry["content"].encode(), PACKET)

    def test_permission_failure_does_not_create_fork(self):
        self.errors[FORK] = [403]
        with self.assertRaises(RuntimeError):
            self.send()
        self.assertFalse(self.posts)
        self.sleep.assert_not_called()

    def test_missing_gh_does_not_submit(self):
        self.gh.side_effect = FileNotFoundError()
        with self.assertRaisesRegex(RuntimeError, "gh auth login"):
            self.send()
        self.assertFalse(self.posts)

    def test_retry_reuses_existing_open_or_closed_pr_without_claiming_receipt(self):
        for status in ("open", "closed"):
            self.pulls = [{"state": status, "merged_at": None, "html_url": PR_URL}]
            self.assertEqual(self.send(), PR_URL)
            self.assertEqual(self.query["head"], [f"student:codex/rps-{TAG}"])
            self.assertFalse(self.posts)

    def test_api_accepts_explicit_write_method(self):
        self.gh.side_effect = None
        self.gh.return_value = subprocess.CompletedProcess([], 0, stdout=b"{}")
        for method in ("PUT", "PATCH"):
            upload._api("endpoint", {"test": 1}, method=method)
            self.assertEqual(self.gh.call_args.args[0][5:], ["--method", method, "--input", "-"])
            self.assertEqual(json.loads(self.gh.call_args.kwargs["input"]), {"test": 1})

    def test_retry_after_branch_created_but_no_pr(self):
        ref = f"refs/heads/codex/rps-{TAG}"
        with patch.object(upload, "_api") as api:
            api.side_effect = [{"login": "student"}, {"parent": {"full_name": upload.UPSTREAM}},
                               [], [{"ref": ref, "object": {"sha": "found"}}],
                               {"sha": "second"}, {"parents": [{"sha": "first"}], "tree": {"sha": "correct"}},
                               {"status": "ahead"}, {"commit": {"tree": {"sha": "old-tree"}}},
                               {"sha": "correct"}, {"html_url": PR_URL}]
            self.assertEqual(self.send(), PR_URL)
            self.assertEqual(api.call_args_list[8].args[1]["base_tree"], "old-tree")
            self.assertEqual(api.call_args_list[-1].args[0], f"{UPSTREAM}/pulls")

    def test_wrong_fork_parent_prevents_writes(self):
        self.parent = "someone/another-project"
        with self.assertRaises(ValueError):
            self.send()
        self.assertFalse(self.posts)


if __name__ == "__main__":
    unittest.main()
