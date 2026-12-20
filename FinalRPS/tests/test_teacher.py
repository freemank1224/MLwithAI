"""模拟 GitHub 文件和教师目录，完整执行发码、断线重试、导出、封账。"""
from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet

from arena import attempts, fixed, ledger, protocol, teacher
from arena.report import parse_report


class TeacherTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.private = self.root / "private"
        self.private.mkdir()
        self.key = Fernet.generate_key()
        self.password = "test-only-password"
        (self.private / "record.key").write_bytes(self.key + b"\n")
        (self.private / "teacher-password.txt").write_text(self.password + "\n")
        (self.root / "fixed.sha256").write_text("b" * 64)
        self.remote = {}
        self.output = StringIO()
        for p in (patch.object(teacher, "ROOT", self.root), patch.object(ledger, "ROOT", self.root),
                  patch.object(fixed, "ROOT", self.root),
                  patch.object(fixed, "load_fixed", return_value=("b" * 64, None, [0, 1, 2] * 2, 3))):
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(teacher, "registry")
        self.registry = p.start()
        self.addCleanup(p.stop)
        self.registry.create.side_effect = self.create
        self.registry.read.side_effect = lambda student: (self.remote[student], "sha")
        self.registry.update.side_effect = self.update

    def create(self, student, raw):
        if student in self.remote:
            raise RuntimeError("已登记")
        self.remote[student] = raw

    def update(self, student, transform):
        changed, state = transform(self.remote[student])
        if changed is not None:
            self.remote[student] = changed
        return state

    def cli(self, *args, status=0):
        with redirect_stdout(self.output), redirect_stderr(self.output):
            self.assertEqual(teacher.main(args), status)
        self.assertNotIn(self.password, self.output.getvalue())
        self.assertNotIn(self.key.decode(), self.output.getvalue())

    def codes(self):
        path = self.private / "codes" / "RPS-S1.txt"
        if os.name != "nt":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        line, *codes = path.read_text().splitlines()
        self.assertEqual(line, "S1  @alice")
        self.assertEqual(len(set(codes)), 5)
        for code in codes:
            self.assertNotIn(code, self.output.getvalue())
        return codes

    def test_unique_registration_and_batch_repeat(self):
        source = self.private / "list.txt"
        source.write_text("# 课程名单\nAlice=s1\n\nbob=S2\n", encoding="utf-8-sig")
        self.cli("issue", "--roster", str(source))
        first = self.codes()
        self.cli("issue", "--roster", str(source))
        self.cli("issue", "s1", "Bob", status=1)
        self.cli("issue", "S3", "aLicE", status=1)
        self.assertEqual(first, self.codes())
        self.assertEqual(self.registry.create.call_count, 2)
        self.assertEqual(set(self.remote), {"S1", "S2"})
        for code in first:
            self.assertNotIn(code.encode(), self.remote["S1"])
        self.assertNotIn(self.password.encode(), self.remote["S1"])

    def test_failure_and_lost_receipt_do_not_mint_fresh_codes(self):
        self.registry.create.side_effect = RuntimeError("断网")
        self.registry.read.side_effect = RuntimeError("断网")
        self.cli("issue", "s1", "alice", status=1)
        initial = self.registry.create.call_args.args[1]
        self.cli("issue", "S2", "alice", status=1)
        self.remote["S1"] = initial
        self.registry.read.side_effect = lambda student: (self.remote[student], "sha")
        self.cli("issue", "S1", "Alice")
        self.assertEqual(self.registry.create.call_args.args[1], initial)
        state = ledger.unpack(initial, self.key, "S1")
        self.assertIsNone(attempts.authorize(state, "s1", "alice", self.codes()[0], "a" * 64))
        self.assertEqual(self.registry.create.call_count, 2)

    def scored(self):
        self.cli("issue", "S1", "alice")
        state = ledger.unpack(self.remote["S1"], self.key, "S1")
        codes = self.codes()
        rows = [dict(stage="photos", target=t, prediction=t, confidence=1, latency_ms=.5,
                     stable=True) for t in protocol.LABELS]
        design = {"model_sha256": "a" * 64, "parameters": 9,
                  "training": {"epochs": 1, "best_epoch": 1, "val_accuracy": 1.,
                               "train_counts": [5] * 3, "val_counts": [1] * 3, "batch_size": 3,
                               "lr": .001, "optimizer": "Adam", "loss": "CrossEntropyLoss"},
                  "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                              "stride": [1, 1], "padding": [0, 0]}]}
        for index, predictions in ((4, "012012"), (0, "012120")):
            hidden = fixed._summary("b" * 64, [0, 1, 2] * 2, 3, predictions)
            report = protocol.make_report("s1", "a" * 64, rows, hidden, mode="photos", design=design)
            attempts.record(state, "s1", "alice", codes[index], str(index) * 64, report)
        self.remote["S1"] = ledger._pack(state, self.key)
        return state

    def test_export_attempts_checks_each_entry(self):
        state = self.scored()
        self.cli("export")
        self.assertIn("只能复算公式", self.output.getvalue())
        path = self.private / "attempts.csv"
        with path.open(encoding="utf-8-sig") as stream:
            header, best, second = csv.reader(stream)
        self.assertEqual(len(header), len(best))
        self.assertEqual(best[:4], ["S1", "alice", "1", state["entries"][0]["created_utc"]])
        self.assertEqual(best[4:10], ["75.0", "25.0", "100.0", "是", "a" * 64, "5"])
        self.assertEqual(second[6:10], ["87.5", "", "a" * 64, "1"])
        state["entries"][1]["report"]["score"]["total"] = 100
        self.remote["S1"] = ledger._pack(state, self.key)
        self.cli("export", status=1)
        self.assertIn("复核失败", path.read_text(encoding="utf-8-sig"))
        self.registry.publish.assert_not_called()

    def test_close_then_retry_only_publishes_best(self):
        state = self.scored()
        self.cli("issue", "s2", "bob")
        self.registry.publish.side_effect = [RuntimeError("超时"), None]
        self.cli("close", "s1", status=1)
        sealed = self.remote["S1"]
        self.cli("close", "--all")
        self.assertEqual(sealed, self.remote["S1"])
        self.assertTrue(ledger.unpack(self.remote["S2"], self.key, "S2")["closed_utc"])
        first, second = self.registry.publish.call_args_list
        self.assertEqual(first, second)
        self.assertEqual(first.args[0], "S1")
        self.assertEqual(parse_report(first.args[1]), attempts.best(state)["report"])

    def test_close_refuses_mismatched_identity_before_writing(self):
        self.cli("issue", "s1", "alice")
        other, _ = ledger.enroll("s1", "bob", self.password, self.key)
        self.remote["S1"] = other
        self.cli("close", "s1", status=1)
        self.assertEqual(self.remote["S1"], other)
        self.registry.publish.assert_not_called()
