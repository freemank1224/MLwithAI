"""使用临时密钥、虚构账号与六个模拟标签验证正式成绩的收取与封账。"""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet

from arena import attempts, fixed, ledger, protocol


class LedgerTests(unittest.TestCase):
    student = "S01"
    login = "classmate-test-user"
    version = "b" * 64
    labels = [0, 1, 2] * 2

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pin = Path(temp.name) / "fixed.sha256"
        self.pin.write_text(self.version, encoding="ascii")
        root = patch.object(ledger, "ROOT", self.pin.parent)
        package = patch.object(fixed, "load_fixed", return_value=(self.version, None, self.labels, 3))
        for mock in (root, package):
            mock.start()
            self.addCleanup(mock.stop)
        self.key = Fernet.generate_key()
        self.password = "dummy-package-password"
        self.raw, self.codes = ledger.enroll("s01", self.login.upper(), self.password, self.key)
        self.proofs = [sha256(code.encode("ascii")).hexdigest() for code in self.codes]

    def report(self, predictions="012012"):
        design = {"model_sha256": "a" * 64, "parameters": 9,
                  "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                              "stride": [1, 1], "padding": [0, 0]}],
                  "training": {"epochs": 1, "best_epoch": 1, "val_accuracy": 1.0,
                               "train_counts": [5] * 3, "val_counts": [1] * 3, "batch_size": 3,
                               "lr": .001, "optimizer": "Adam", "loss": "CrossEntropyLoss"}}
        rows = [dict(stage="photos", target=t, prediction=t, confidence=.9, latency_ms=.5,
                     stable=True) for t in protocol.LABELS]
        hidden = fixed._summary(self.version, self.labels, 3, predictions)
        report = protocol.make_report(self.student, "a" * 64, rows, hidden, mode="photos", design=design)
        report["created_utc"] = "2000-01-01T00:00:00.000000Z"
        return report

    def view(self, raw, i):
        return ledger.view(raw, self.student, self.login, self.proofs[i])

    def accept(self, raw, packet):
        return ledger.accept(raw, self.key, self.student, self.login, packet)

    def test_only_teacher_can_open_state_and_each_code_opens_its_receipt(self):
        state = ledger.unpack(self.raw, self.key, "s01")
        self.assertEqual((state["student_id"], state["login"], state["entries"]),
                         (self.student, self.login, []))
        self.assertEqual(len(set(self.codes)), 5)
        self.assertEqual(state["code_hashes"], self.proofs)
        for i, code in enumerate(self.codes):
            receipt = self.view(self.raw, i)
            self.assertEqual((receipt["count"], receipt["best"], receipt["used"], receipt["closed"]),
                             (0, None, None, False))
            self.assertEqual(ledger.test_password(receipt, code), self.password)
            with self.assertRaises(ValueError):
                ledger.test_password(receipt, self.codes[i - 1])
        with self.assertRaises(ValueError):
            ledger.unpack(self.raw, Fernet.generate_key(), self.student)

    def test_no_plaintext_credentials_in_registry_packet_or_receipt(self):
        packet = ledger.packet(self.report(), self.proofs[1])
        raw, _ = self.accept(self.raw, packet)
        for public in (self.raw, raw, packet):
            for secret in (self.key, self.login.encode(), b'"score"', b'"model_sha256"'):
                self.assertNotIn(secret, public)
        for blob in (self.raw, raw, packet, protocol.canonical(self.view(raw, 0))):
            for secret in [self.password, *self.codes, *self.proofs]:
                self.assertNotIn(secret.encode(), blob)

    def test_wrong_identity_unknown_code_and_wrong_version_cannot_submit(self):
        packet = ledger.packet(self.report(), self.proofs[0])
        for student, login in (("s02", self.login), ("s01", "other")):
            with self.assertRaises(ValueError):
                ledger.view(self.raw, student, login, self.proofs[0])
            with self.assertRaises(ValueError):
                ledger.accept(self.raw, self.key, student, login, packet)
        with self.assertRaises(ValueError):
            ledger.view(self.raw, self.student, self.login, "c" * 64)
        with self.assertRaises(ValueError):
            self.accept(self.raw, ledger.packet(self.report(), "c" * 64))
        with self.assertRaises(ValueError):
            self.accept(self.raw, ledger.packet(dict(self.report(), student_id="S02"), self.proofs[0]))
        self.pin.write_text("f" * 64, encoding="ascii")
        with self.assertRaises(ValueError):
            self.view(self.raw, 0)
        with self.assertRaises(ValueError):
            self.accept(self.raw, packet)

    def test_timestamp_replaced_and_exact_replay_returns_original_without_writing(self):
        report = self.report("012120")
        packet = ledger.packet(report, self.proofs[2])
        before = datetime.now(timezone.utc)
        raw, state = self.accept(self.raw, packet)
        entry, = state["entries"]
        stamp = datetime.strptime(entry["created_utc"], "%Y-%m-%dT%H:%M:%S.%fZ")
        self.assertTrue(before <= stamp.replace(tzinfo=timezone.utc) <= datetime.now(timezone.utc))
        self.assertNotEqual(entry["created_utc"], report["created_utc"])
        self.assertEqual(entry["report"]["created_utc"], entry["created_utc"])
        self.assertEqual(ledger.unpack(raw, self.key, self.student), state)
        self.assertEqual(self.accept(raw, packet), (None, state))
        used = self.view(raw, 2)
        self.assertEqual((used["count"], used["best"], used["used"], used["unlock"]),
                         (1, 87.5, sha256(packet).hexdigest(), None))
        with self.assertRaises(ValueError):
            ledger.test_password(used, self.codes[2])
        with self.assertRaises(ValueError):
            self.accept(raw, ledger.packet(self.report(), self.proofs[2]))
        other = self.view(raw, 1)
        self.assertEqual((other["count"], other["best"], other["used"]), (1, 87.5, None))
        self.assertEqual(ledger.test_password(other, self.codes[1]), self.password)

    def test_fifth_acceptance_closes_and_preserves_first_highest_full_report(self):
        raw = self.raw
        for i, predictions in enumerate(("012120", "012012", "120120", "012012", "012120")):
            packet = ledger.packet(self.report(predictions), self.proofs[i])
            raw, state = self.accept(raw, packet)
            receipt = self.view(raw, i)
            self.assertEqual((receipt["count"], receipt["closed"]), (i + 1, i == 4))
        self.assertEqual(receipt["best"], 100)
        self.assertEqual(attempts.best(state), state["entries"][1])
        self.assertEqual(state["closed_utc"], state["entries"][-1]["created_utc"])
        self.assertEqual(self.accept(raw, packet), (None, state))
        self.assertEqual(ledger.close_record(raw, self.key, "s01"), (None, state))
        with self.assertRaises(ValueError):
            self.accept(raw, ledger.packet(self.report(), self.proofs[0]))

    def test_manual_close_blocks_even_an_unused_code(self):
        packet = ledger.packet(self.report(), self.proofs[0])
        raw, _ = self.accept(self.raw, packet)
        closed, state = ledger.close_record(raw, self.key, "S01")
        self.assertEqual(self.accept(closed, packet), (None, state))
        receipt = self.view(closed, 4)
        self.assertTrue(receipt["closed"])
        self.assertIsNone(receipt["unlock"])
        with self.assertRaises(ValueError):
            ledger.test_password(receipt, self.codes[4])
        with self.assertRaises(ValueError):
            self.accept(closed, ledger.packet(self.report(), self.proofs[4]))

    def test_reject_corrupt_packet_and_mismatched_score_before_recording(self):
        packet = ledger.packet(self.report(), self.proofs[0])
        position = len(packet) // 2
        changed = b"A" if packet[position] != ord("A") else b"B"
        for bad in (packet[:-1], packet[:position] + changed + packet[position + 1:]):
            with self.assertRaises(ValueError):
                self.accept(self.raw, bad)
        # 模拟客户端没有执行本地报告核对。收取端仍须独立重算。
        wrong = self.report("012120")
        wrong["score"]["total"] = 100
        with patch.object(ledger, "render_report"):
            invalid = ledger.packet(wrong, self.proofs[0])
        with self.assertRaises(ValueError):
            self.accept(self.raw, invalid)
        damaged = json.loads(self.raw)
        damaged["teacher"] = damaged["teacher"][:-10]
        with self.assertRaises(ValueError):
            self.accept(protocol.canonical(damaged), packet)
        _, state = self.accept(self.raw, packet)
        self.assertEqual(len(state["entries"]), 1)

    def test_two_machines_with_one_code_only_one_update_commits(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier, Lock
        from arena import registry

        gate, lock = Barrier(2, timeout=5), Lock()
        remote = {"data": self.raw, "version": 0}

        def read(student):
            with lock:
                raw, version = remote["data"], remote["version"]
            if version == 0:
                gate.wait()
            return raw, str(version)

        def write(path, branch, raw, sha):
            with lock:
                if sha != str(remote["version"]):
                    raise RuntimeError("HTTP 409")
                remote.update(data=raw, version=remote["version"] + 1)

        def submit(predictions):
            packet = ledger.packet(self.report(predictions), self.proofs[0])
            try:
                registry.update(self.student, lambda raw: self.accept(raw, packet))
                return True
            except ValueError as error:
                self.assertIn("已使用", str(error))
                return False

        with patch.object(registry, "read", read), patch.object(registry, "_write", write), \
                patch.object(registry, "sleep"), ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(submit, ["012012", "012120"])), 1)
        self.assertEqual(remote["version"], 1)
        self.assertEqual(self.view(remote["data"], 0)["count"], 1)
