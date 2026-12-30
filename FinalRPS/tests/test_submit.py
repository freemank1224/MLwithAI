"""学生本机到正式收取的往返。模拟摄像头、模型和网络，用临时密钥实际加密、核验。"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from cryptography.fernet import Fernet

from arena import fixed, ledger, play_rps, protocol, registry, seal, submit, upload


class SubmitTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        for module in (ledger, submit, fixed, play_rps):
            stack.enter_context(patch.object(module, "ROOT", self.root))
        stack.enter_context(patch.object(fixed, "_verified_labels", None))
        stack.enter_context(patch.object(play_rps, "verify_course"))
        stack.enter_context(patch.object(submit, "sleep"))
        stack.enter_context(patch("subprocess.run", side_effect=AssertionError("禁止联网")))
        self.log = StringIO()
        stack.enter_context(redirect_stdout(self.log))
        stack.enter_context(redirect_stderr(self.log))

        self.model = Mock(return_value=SimpleNamespace(sha256="a" * 64))
        self.photos = Mock(return_value=[
            dict(stage="photos", target=t, prediction=t, confidence=.9, latency_ms=.5, stable=True)
            for t in protocol.LABELS])
        self.camera = Mock(return_value=[])
        stack.enter_context(patch.dict(sys.modules, {
            "arena.model": SimpleNamespace(Predictor=self.model, evaluate_photos=self.photos),
            "arena.live": SimpleNamespace(run_live=self.camera),
        }))
        self.folder = self.root / "submissions" / "s01"
        self.folder.mkdir(parents=True)
        (self.folder.parent / "current.txt").write_text("s01\n")
        design = {"model_sha256": "a" * 64, "parameters": 9,
                  "training": {"epochs": 1, "best_epoch": 1, "val_accuracy": 1.,
                               "train_counts": [5] * 3, "val_counts": [1] * 3, "batch_size": 3,
                               "lr": .001, "optimizer": "Adam", "loss": "CrossEntropyLoss"},
                  "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                              "stride": [1, 1], "padding": [0, 0]}]}
        (self.folder / "design.json").write_bytes(protocol.canonical(design))
        (self.root / "fixed.enc").write_bytes(seal.HEADER.pack(seal.MAGIC, 3, 3, bytes(16)))
        (self.root / "fixed.sha256").write_text("b" * 64)
        summary = fixed._summary("b" * 64, [0, 1, 2] * 2, 3, "012120")
        self.evaluate = stack.enter_context(patch.object(fixed, "evaluate_fixed", return_value=summary))

        self.key = Fernet.generate_key()
        self.raw, self.codes = ledger.enroll("S01", "student", "TEST_ONLY", self.key)
        self.prompt = stack.enter_context(patch("getpass.getpass", return_value=self.codes[0]))
        self.login = stack.enter_context(patch.object(upload, "_api", return_value={"login": "Student"}))
        self.read = stack.enter_context(patch.object(registry, "read", side_effect=lambda _: (self.raw, "sha")))
        self.send = stack.enter_context(patch.object(upload, "upload_packet", side_effect=self.receive))

    def receive(self, student, data, login):
        changed, _ = ledger.accept(self.raw, self.key, student, login, data)
        if changed:
            self.raw = changed
        return "https://example.invalid/42"

    def entries(self):
        return ledger.unpack(self.raw, self.key, "s01")["entries"]

    def personal(self):
        self.assertEqual(play_rps.main(["--photos", "--personal-only"]), 0)
        self.assertTrue((self.folder / "personal.json").is_file())

    def test_personal_practice_and_offline_never_contact_server_or_use_quota(self):
        for _ in range(6):
            self.personal()
        self.assertEqual(play_rps.main(["--photos", "--offline"]), 0)
        self.photos.return_value[0]["prediction"] = "paper"
        self.assertEqual(play_rps.main(["--photos"]), 0)
        self.assertEqual(play_rps.main(["--teacher"]), 1)
        with self.assertRaises(SystemExit):
            play_rps.main(["--teacher", "--offline"])
        for mock in (self.prompt, self.login, self.read, self.evaluate, self.send):
            mock.assert_not_called()
        self.assertFalse(self.entries())

    def test_cancel_and_duel_leave_no_records(self):
        for args in ([], ["--duel"]):
            self.assertEqual(play_rps.main(args), 0)
        self.assertTrue(self.camera.call_args.kwargs["duel"])
        self.assertFalse((self.folder / "personal.json").exists())
        self.assertFalse((self.root / "outbox").exists())
        self.login.assert_not_called()

    def test_cancel_invalid_code_wrong_account_and_closed_class_do_not_test(self):
        self.personal()
        self.prompt.side_effect = [EOFError(), "", "A" * 24, self.codes[0], self.codes[0]]
        for _ in range(3):
            self.assertEqual(play_rps.main(["--teacher"]), 1)
        self.login.return_value = {"login": "other"}
        self.assertEqual(play_rps.main(["--teacher"]), 1)
        self.login.return_value = {"login": "student"}
        self.raw, _ = ledger.close_record(self.raw, self.key, "s01")
        self.assertEqual(play_rps.main(["--teacher"]), 0)
        self.evaluate.assert_not_called()
        self.send.assert_not_called()
        self.assertFalse(self.entries())

    def test_invalid_package_does_not_consume_code(self):
        self.personal()
        self.evaluate.return_value = {"status": "invalid"}
        self.assertEqual(play_rps.main(["--teacher"]), 1)
        self.assertNotIn("本次总分", self.log.getvalue())
        self.send.assert_not_called()
        self.assertFalse(self.entries())
        self.assertFalse((self.root / "outbox").exists())

    def test_current_result_visible_before_upload_even_below_best(self):
        self.personal()
        lower_score = self.evaluate.return_value
        self.evaluate.return_value = fixed._summary("b" * 64, [0, 1, 2] * 2, 3, "012012")
        self.assertEqual(play_rps.main(["--teacher"]), 0)
        self.log.seek(0)
        self.log.truncate()
        self.prompt.return_value = self.codes[1]
        self.evaluate.return_value = lower_score

        def inspect_then_receive(student, data, login):
            output = self.log.getvalue()
            self.assertIn("本次总分 87.50/100", output)
            self.assertIn("个人阶段 75.00/75", output)
            self.assertIn("教师测试 12.50/25", output)
            self.assertIn("3/6", output)
            self.assertIn("准确率 50.00%", output)
            self.assertIn("待收录", output)
            self.assertNotIn("已收录", output)
            return self.receive(student, data, login)

        self.send.side_effect = inspect_then_receive
        self.assertEqual(play_rps.main(["--teacher"]), 0)
        output = self.log.getvalue()
        self.assertEqual(output.count("本次总分"), 1)
        self.assertIn("正式测试已收录 2/5 次", output)
        self.assertIn("最高分 100.00/100", output)
        self.assertIn("剩余 3 次", output)
        self.assertEqual(len(self.entries()), 2)

    def test_queued_report_shows_score_without_claiming_receipt(self):
        self.personal()
        self.send.side_effect = None
        self.assertEqual(play_rps.main(["--teacher"]), 2)
        output = self.log.getvalue()
        self.assertIn("本次总分 87.50/100", output)
        self.assertIn("尚未确认本次收录", output)
        self.assertNotIn("已确认收录", output)
        self.assertNotIn("最高分", output)
        self.assertEqual(len(list(self.root.rglob("*.packet"))), 1)
        self.assertFalse(self.entries())

    def test_network_failure_saves_only_packet_and_retry_needs_no_model(self):
        self.personal()
        self.send.side_effect = OSError("offline")
        self.assertEqual(play_rps.main(["--teacher"]), 2)
        self.assertIn("本次总分 87.50/100", self.log.getvalue())
        self.assertIn("待收录", self.log.getvalue())
        self.assertNotIn("已收录", self.log.getvalue())
        packet, = self.root.rglob("*.packet")
        data = packet.read_bytes()
        upload.check_packet(data)
        self.assertEqual(self.send.call_args.args, ("s01", data, "student"))
        self.assertFalse(self.entries())
        self.assertFalse(list(self.root.rglob("*.md")))
        self.evaluate.assert_called_once()
        self.assertEqual(self.evaluate.call_args.kwargs["password"], "TEST_ONLY")
        self.model.reset_mock()
        self.photos.reset_mock()
        self.send.side_effect = self.receive
        self.prompt.return_value = self.codes[1]
        self.assertEqual(play_rps.main(["--retry"]), 1)
        self.assertTrue(packet.exists())
        self.prompt.return_value = self.codes[0]
        self.assertEqual(play_rps.main(["--retry"]), 0)
        self.assertFalse(packet.exists())
        self.assertEqual(self.send.call_args.args[1], data)
        self.assertEqual(play_rps.main(["--status"]), 0)
        self.assertEqual(len(self.entries()), 1)
        self.assertIn("1/5", self.log.getvalue())
        self.assertIn("87.50/100", self.log.getvalue())
        for private in ("TEST_ONLY", self.codes[0], "predictions", "model_sha256"):
            self.assertNotIn(private, self.log.getvalue())
            self.assertNotIn(private.encode(), data)
        self.model.assert_not_called()
        self.photos.assert_not_called()
        self.evaluate.assert_called_once()

    def test_automatic_retry_and_used_code_never_retest(self):
        self.personal()
        self.send.side_effect = RuntimeError("offline")
        self.assertEqual(play_rps.main(["--teacher"]), 2)
        self.send.side_effect = self.receive
        self.assertEqual(play_rps.main(["--teacher"]), 0)
        self.assertEqual(play_rps.main(["--teacher"]), 0)
        self.assertEqual(self.send.call_count, 2)
        first, retry = self.send.call_args_list
        self.assertEqual(first.args, retry.args)
        self.assertEqual(len(self.entries()), 1)
        self.evaluate.assert_called_once()
        self.assertEqual(self.log.getvalue().count("本次总分"), 1)

    def test_lost_response_after_acceptance_recovers_without_resending(self):
        def lost_response(*args):
            self.receive(*args)
            raise OSError("connection lost")

        self.personal()
        self.send.side_effect = lost_response
        self.assertEqual(play_rps.main(["--teacher"]), 2)
        self.assertEqual(len(self.entries()), 1)
        self.assertEqual(play_rps.main(["--retry"]), 0)
        self.assertEqual(len(self.entries()), 1)
        self.assertFalse(list(self.root.rglob("*.packet")))
        self.send.assert_called_once()
        self.evaluate.assert_called_once()

    def test_five_distinct_codes_show_highest_score_and_close(self):
        self.personal()
        for i, code in enumerate(self.codes):
            self.prompt.return_value = code
            predictions = "012012" if i == 1 else "012120"
            self.evaluate.return_value = fixed._summary("b" * 64, [0, 1, 2] * 2, 3, predictions)
            self.assertEqual(play_rps.main(["--teacher"]), 0)
        self.assertEqual(play_rps.main(["--teacher"]), 0)
        self.log.seek(0)
        self.log.truncate()
        self.prompt.return_value = self.codes[0]
        self.assertEqual(play_rps.main(["--status"]), 0)
        self.assertIn("5/5", self.log.getvalue())
        self.assertIn("100.00/100", self.log.getvalue())
        self.assertNotIn("本次总分", self.log.getvalue())
        self.assertNotIn("剩余", self.log.getvalue())
        self.assertNotIn("87.50", self.log.getvalue())
        self.assertEqual(self.evaluate.call_count, 5)
        self.assertEqual(self.send.call_count, 5)
        self.assertEqual(len(self.entries()), 5)
