"""个人成绩和教师测试之间的检查。只使用标准库和模拟数据。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from arena import fixed, protocol, upload


def personal():
    # 4 张中命中 3 张，识别 45 分，加上速度 15 分恰好达标。
    targets = ("rock", "paper", "scissors", "rock")
    rows = [dict(stage="photos", target=t, prediction=t, confidence=.9, latency_ms=.5,
                 stable=True) for t in targets]
    rows[-1]["prediction"] = "paper"
    design = {"model_sha256": "a" * 64, "parameters": 9,
              "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                          "stride": [1, 1], "padding": [0, 0]}],
              "training": {"epochs": 1, "best_epoch": 1, "val_accuracy": .75,
                           "train_counts": [5] * 3, "val_counts": [2, 1, 1], "batch_size": 3,
                           "lr": .001, "optimizer": "Adam", "loss": "CrossEntropyLoss"}}
    return protocol.make_report("s1", "a" * 64, rows, {"status": "pending"},
                                mode="photos", design=design)


class UnlockTests(unittest.TestCase):
    def setUp(self):
        self.predictor = Mock(sha256="a" * 64)
        self.predictor.predict.side_effect = lambda t: SimpleNamespace(label=t)
        self.labels = [0, 1, 2] * 2
        self.package = ("b" * 64, protocol.LABELS * 2, self.labels, 3)
        check = patch.object(fixed, "verify_course")
        read = patch.object(fixed, "load_fixed", return_value=self.package)
        self.check, self.read = check.start(), read.start()
        self.addCleanup(check.stop)
        self.addCleanup(read.stop)

    def test_threshold_includes_sixty_and_personal_record_is_local_only(self):
        record = personal()
        self.assertEqual(record["score"]["total"], 60)
        with self.assertRaises(ValueError):
            upload.checked_record(record)
        self.read.assert_not_called()
        result = fixed.evaluate_fixed(self.predictor, record)
        self.assertEqual(result["correct"], 6)
        self.check.assert_called_once()
        self.read.assert_called_once()

    def test_just_below_threshold_can_only_get_personal_credit(self):
        record = personal()
        record["rows"][0]["latency_ms"] = .502
        record["score"] = protocol.score("photos", record["rows"])
        self.assertEqual(record["score"]["total"], 59.99)
        with self.assertRaises(ValueError):
            fixed.evaluate_fixed(self.predictor, record)
        record["hidden"] = {"status": "locked"}
        _, raw = upload.checked_record(record)
        self.assertIn(b"59.99 / 100", raw)
        self.read.assert_not_called()

    def test_invalid_records_never_read_the_package(self):
        record = personal()
        for obj, key, value in (
                (record, "student_id", "dEmO"),
                (record, "design", None),
                (record["design"], "training", None),
                (record["design"]["training"], "val_counts", [1, 2, 1]),
                (record["design"], "model_sha256", "c" * 64),
                (record["score"], "total", 75),
                (record["rows"][0], "prediction", "scissors"),
                (record, "hidden", {"status": "locked"}),
                (record, "hidden", fixed._summary("b" * 64, self.labels, 3, "012012"))):
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                fixed.evaluate_fixed(self.predictor, record)
        self.predictor.sha256 = "c" * 64
        with self.assertRaises(ValueError):
            fixed.evaluate_fixed(self.predictor, record)
        self.read.assert_not_called()
        self.predictor.predict.assert_not_called()

    def test_changed_course_code_never_reads_the_package(self):
        self.check.side_effect = ValueError("公共代码已更改")
        with self.assertRaisesRegex(ValueError, "公共代码"):
            fixed.evaluate_fixed(self.predictor, personal())
        self.read.assert_not_called()
        self.predictor.predict.assert_not_called()

    def test_teacher_points_cannot_qualify_a_low_personal_score(self):
        record = personal()
        record["rows"][0]["prediction"] = "scissors"
        record["score"] = protocol.score("photos", record["rows"])
        self.assertEqual(record["score"]["total"], 45)
        with self.assertRaises(ValueError):
            fixed.evaluate_fixed(self.predictor, record)
        # 即使学生伪报满分教师结果并重算总分达到 70，教师端也要先查个人阶段。
        record["hidden"] = fixed._summary("b" * 64, self.labels, 3, "012012")
        record["score"] = protocol.score("photos", record["rows"], record["hidden"])
        self.assertEqual(record["score"]["total"], 70)
        with self.assertRaises(ValueError):
            upload.checked_record(record)
        self.read.assert_not_called()
        self.predictor.predict.assert_not_called()
