"""模拟摄像头和 gh 的进程边界，不开摄像头，不联网，不访问真实 Git 工作树。"""
from base64 import encodebytes
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from arena import fixed, live, model, play_rps, protocol, upload
from arena.report import read_report, render_report


UPSTREAM = f"repos/{upload.UPSTREAM}"
FORK = f"repos/student/{upload.UPSTREAM.split('/')[1]}"
PR_URL = "https://example.invalid/pull/42"


def rows():
    return [
        dict(stage=stage, target=label, prediction="rock", confidence=0.61,
             latency_ms=20.0, stable=True)
        for stage in ("normal", "speed")
        for label in (protocol.LABELS * protocol.ROUNDS)[:protocol.ROUNDS]
    ]


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.outbox = self.root / "outbox"
        self.model_file = self.root / "submissions" / "s007" / "model.onnx"
        self.model_file.parent.mkdir(parents=True)
        self.model_file.write_bytes(b"PRIVATE WEIGHTS")
        (self.root / "submissions/current.txt").write_text("s007\n")
        (self.root / "train.ipynb").write_text("PRIVATE NOTEBOOK")

        self.log = StringIO()
        self.stack.enter_context(redirect_stdout(self.log))
        self.stack.enter_context(redirect_stderr(self.log))
        self.replace(play_rps, "ROOT", new=self.root)
        self.replace(fixed, "ROOT", new=self.root)
        self.predictor = self.replace(model, "Predictor")
        self.predictor.return_value.sha256 = "c" * 64
        self.design = {"model_sha256": "c" * 64, "parameters": 36, "training": None,
                       "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                                   "stride": [1, 1], "padding": [0, 0]}]}
        self.predictor.return_value.design = self.design
        self.camera = self.replace(live, "run_live", return_value=rows())
        self.replace(subprocess, "Popen", side_effect=AssertionError("不应启动真实子进程"))
        self.gh = self.replace(subprocess, "run", side_effect=self.fake_github)
        self.sleep = self.replace(upload, "sleep")
        self.errors = {}
        self.parent = upload.UPSTREAM
        self.pulls = []
        self.posts = {}

    def replace(self, obj, name, **kwargs):
        return self.stack.enter_context(patch.object(obj, name, **kwargs))

    def fake_github(self, cmd, *, input, **kwargs):
        self.assertEqual(cmd[:4], ["gh", "api", "--hostname", "github.com"])
        route = urlsplit(cmd[4])
        if input:
            self.assertEqual(cmd[5:], ["--method", "POST", "--input", "-"])
            self.posts[route.path] = json.loads(input)
        if self.errors.get(route.path):
            code = self.errors[route.path].pop(0)
            return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=f"gh: error (HTTP {code})".encode())
        if route.path.startswith(f"{UPSTREAM}/contents/"):
            self.assertEqual(parse_qs(route.query), {"ref": [upload.BASE]})
            data = {"type": "file", "encoding": "base64", "content": encodebytes(self.saved).decode()}
        elif route.query:
            self.assertEqual(route.path, f"{UPSTREAM}/pulls")
            self.query = parse_qs(route.query)
            data = self.pulls
        elif route.path.startswith(f"{FORK}/git/matching-refs/heads/"):
            data = []
        else:
            data = {
                "user": {"login": "student"},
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

    def cli(self, *args):
        with patch.object(sys, "argv", ["arena/play_rps.py", *map(str, args)]):
            return play_rps.main()

    def test_auto_pr_only_contains_reconstructed_report(self):
        self.assertEqual(self.cli("--camera", 1), 0)
        self.predictor.assert_called_once_with(self.model_file)
        self.camera.assert_called_once_with(self.predictor.return_value, 1, duel=False)
        path, = self.outbox.glob("*.md")
        report = read_report(path)
        self.assertEqual(path.name, "RPS-S007.md")
        self.assertEqual(list(self.outbox.iterdir()), [path])
        self.assertEqual(report["design"], self.design)
        self.assertEqual(self.posts[f"{FORK}/git/trees"], {
            "base_tree": "base-tree",
            "tree": [{"path": f"FinalRPS/results/reports/{path.name}", "mode": "100644",
                      "type": "blob", "content": render_report(report).decode()}],
        })
        self.assertEqual(self.posts[f"{FORK}/git/commits"]["parents"], ["main-sha"])
        ref = self.posts[f"{FORK}/git/refs"]
        self.assertEqual(ref["sha"], "new-commit")
        pr = self.posts[f"{UPSTREAM}/pulls"]
        self.assertEqual(pr["head"], "student:" + ref["ref"].removeprefix("refs/heads/"))
        self.assertEqual(self.query, {"head": [pr["head"]], "base": ["main"], "state": ["all"]})
        self.assertTrue(pr["draft"])
        self.assertIn("s007", pr["title"])
        self.assertIn(f"{report['score']['total']:.2f}", pr["title"])
        self.assertEqual(len(self.posts), 4)
        self.assertNotIn("PRIVATE", json.dumps(self.posts))
        self.assertIn(PR_URL, self.log.getvalue())

    def test_falls_back_to_model_when_local_summary_does_not_match(self):
        info = self.model_file.with_name("design.json")
        for extra in ({"model_sha256": "d" * 64}, {"notes": "PRIVATE NOTES"}):
            info.write_bytes(protocol.canonical(dict(self.design, parameters=999, **extra)))
            self.assertEqual(self.cli("--offline"), 0)
            path, = self.outbox.iterdir()
            self.assertEqual(read_report(path)["design"], self.design)
        self.gh.assert_not_called()

    def test_first_upload_creates_fork_once_and_waits_for_main(self):
        self.errors = {FORK: [404, 404], f"{FORK}/branches/main": [404]}
        self.assertEqual(self.cli(), 0)
        self.assertEqual(self.posts[f"{UPSTREAM}/forks"], {"default_branch_only": True})
        routes = [call.args[0][4] for call in self.gh.call_args_list]
        self.assertEqual(routes.count(f"{UPSTREAM}/forks"), 1)
        self.assertEqual(routes.count(f"{FORK}/branches/main"), 2)
        self.assertIn(PR_URL, self.log.getvalue())

    def test_slow_fork_preserves_record_for_retry(self):
        self.errors[FORK] = [404] * 10
        self.assertEqual(self.cli(), 2)
        self.assertEqual(list(self.posts), [f"{UPSTREAM}/forks"])
        self.assertIn("--retry", self.log.getvalue())
        path, = self.outbox.glob("*.md")
        self.errors.clear()
        self.assertEqual(self.cli("--retry", path), 0)
        self.camera.assert_called_once()

    def test_permission_failure_does_not_create_fork(self):
        self.errors[FORK] = [403]
        self.assertEqual(self.cli(), 2)
        self.assertFalse(self.posts)
        self.sleep.assert_not_called()

    def test_retry_uses_saved_bytes_and_reuses_existing_pr(self):
        self.gh.side_effect = FileNotFoundError()
        self.assertEqual(self.cli(), 2)
        self.assertIn("--retry", self.log.getvalue())
        path, = self.outbox.glob("*.md")
        self.gh.side_effect = self.fake_github
        self.assertEqual(self.cli("--retry", path), 0)
        entry, = self.posts[f"{FORK}/git/trees"]["tree"]
        self.assertEqual(entry["content"].encode(), path.read_bytes())
        self.posts.clear()
        self.pulls = [{"state": "open", "merged_at": None, "html_url": PR_URL}]
        self.assertEqual(self.cli("--retry", path), 0)
        self.assertFalse(self.posts)
        self.predictor.assert_called_once()
        self.camera.assert_called_once()

    def test_retry_closed_pr_only_when_main_has_exact_record(self):
        self.assertEqual(self.cli("--offline"), 0)
        path, = self.outbox.glob("*.md")
        self.pulls = [{"state": "closed", "merged_at": None, "html_url": PR_URL}]
        self.saved = path.read_bytes()
        self.assertEqual(self.cli("--retry", path), 0)
        self.assertIn(PR_URL, self.log.getvalue())
        self.saved += b" "
        self.assertEqual(self.cli("--retry", path), 2)
        self.errors[f"{UPSTREAM}/contents/{upload.RECORDS}{path.name}"] = [404]
        self.assertEqual(self.cli("--retry", path), 2)
        self.assertFalse(self.posts)

    def test_api_accepts_explicit_write_method(self):
        self.gh.side_effect = None
        self.gh.return_value = subprocess.CompletedProcess([], 0, stdout=b"{}")
        for method in ("PUT", "PATCH"):
            upload._api("endpoint", {"test": 1}, method=method)
            self.assertEqual(self.gh.call_args.args[0][5:], ["--method", method, "--input", "-"])
            self.assertEqual(json.loads(self.gh.call_args.kwargs["input"]), {"test": 1})

    def test_offline_and_demo_never_submit(self):
        self.assertEqual(self.cli("--offline"), 0)
        self.assertEqual(self.cli("--student", "DeMo"), 0)
        paths = {read_report(p)["student_id"]: p for p in self.outbox.glob("*.md")}
        self.assertEqual(set(paths), {"s007", "DeMo"})
        self.assertEqual(self.cli("--retry", paths["DeMo"]), 2)
        with self.assertRaises(SystemExit):
            self.cli("--retry", paths["s007"], "--offline")
        self.gh.assert_not_called()

    def test_cancel_and_duel_leave_no_records(self):
        self.camera.return_value = []
        self.assertEqual(self.cli(), 0)
        self.assertEqual(self.cli("--duel"), 0)
        self.assertTrue(self.camera.call_args.kwargs["duel"])
        self.assertFalse(self.outbox.exists())
        self.gh.assert_not_called()

    def test_tampering_is_rejected_before_network(self):
        report = protocol.make_report("s007", "c" * 64, rows(), design=self.design)
        for obj, field, value in [(report, "model", "PRIVATE"), (report["rows"][0], "image", "PRIVATE"),
                                  (report["score"], "total", 100), (report, "student_id", "../s007")]:
            with self.subTest(field=field), patch.dict(obj, {field: value}), self.assertRaises(ValueError):
                upload.upload_report(report)
        self.gh.assert_not_called()

    def test_retry_rechecks_totals_and_hidden_fields_before_network(self):
        self.assertEqual(self.cli("--offline"), 0)
        path, = self.outbox.glob("*.md")
        report = read_report(path)
        raw = path.read_bytes()
        original = protocol.canonical(report)
        del report["hidden"]
        path.write_bytes(raw.replace(original, protocol.canonical(report)))
        self.assertEqual(self.cli("--retry", path), 2)
        report = json.loads(original)
        report["score"]["total"] += 1
        path.write_bytes(raw.replace(original, protocol.canonical(report)))
        self.assertEqual(self.cli("--retry", path), 2)
        self.gh.assert_not_called()

    def test_retry_after_branch_created_but_no_pr(self):
        report = protocol.make_report("s007", "c" * 64, rows(), design=self.design)
        ref = f"refs/heads/codex/rps-{protocol.digest(report)[:24]}"
        with patch.object(upload, "_api") as api:
            api.side_effect = [{"login": "student"}, {"parent": {"full_name": upload.UPSTREAM}},
                               [], [{"ref": ref, "object": {"sha": "found"}}],
                               {"sha": "second"}, {"parents": [{"sha": "first"}], "tree": {"sha": "correct"}},
                               {"status": "ahead"}, {"commit": {"tree": {"sha": "old-tree"}}},
                               {"sha": "correct"}, {"html_url": PR_URL}]
            self.assertEqual(upload.upload_report(report), PR_URL)
            self.assertEqual(api.call_args_list[8].args[1]["base_tree"], "old-tree")
            self.assertEqual(api.call_args_list[-1].args[0], f"{UPSTREAM}/pulls")

    def test_wrong_fork_parent_prevents_writes(self):
        self.parent = "someone/another-project"
        self.assertEqual(self.cli(), 2)
        self.assertFalse(self.posts)


if __name__ == "__main__":
    unittest.main()
