"""个人测试、固定测试和总分的边界。"""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from arena import fixed, grades, protocol, upload


def samples(stages=("normal", "speed"), n=20, ms=.5):
    return [dict(stage=stage, target=label, prediction=label, confidence=.99, stable=True,
                 latency_ms=ms)
            for stage in stages for label in (protocol.LABELS * n)[:n]]


class ScoreTests(unittest.TestCase):
    def test_partial_credit_and_missing_cap(self):
        rows = samples()
        for status in ("missing", "invalid"):
            report = protocol.make_report("s01", "a" * 64, rows, {"status": status})
            self.assertEqual(report["score"]["total"], 75)
            self.assertEqual(report["score"]["hidden_points"], 0)
        labels = [0, 1, 2] * 2
        design = {"model_sha256": "a" * 64, "parameters": 9,
                  "training": {"epochs": 1, "best_epoch": 1, "val_accuracy": 1.0,
                               "train_counts": [5] * 3, "val_counts": [1] * 3,
                               "batch_size": 3, "lr": .001, "optimizer": "Adam", "loss": "CrossEntropyLoss"},
                  "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                              "stride": [1, 1], "padding": [0, 0]}]}
        with patch.object(fixed, "load_fixed", return_value=("b" * 64, None, labels, 3)):
            for predicted, expected in [("012012", 100), ("012120", 87.5), ("120120", 75)]:
                hidden = fixed._summary("b" * 64, labels, 3, predicted)
                report = protocol.make_report("s01", "a" * 64, rows, hidden, design=design)
                self.assertEqual(report["score"]["total"], expected)
                self.assertNotIn("labels", hidden)
                with patch.dict(hidden, {"correct": 99}), self.assertRaises(ValueError):
                    protocol.validate(report)
                with patch.dict(hidden, {"predictions": predicted[:-1]}), self.assertRaises(ValueError):
                    protocol.validate(report)

    def test_personal_photos(self):
        rows = samples(("photos",), 3)
        rows[0]["prediction"] = "paper"
        report = protocol.make_report("s01", "a" * 64, rows, mode="photos")
        self.assertEqual(report["score"]["personal_points"], 40)
        self.assertEqual(report["score"]["total"], 55)
        with self.assertRaises(ValueError):
            protocol.score("photos", rows[:2])

    def test_live_stability_deadline_and_speed(self):
        rows = samples()
        rows[0]["stable"] = False
        rows[-1]["latency_ms"] = 150.0001
        rows[-2]["latency_ms"] = 150
        result = protocol.score("live", rows)
        self.assertEqual(result["correct"], 38)
        self.assertEqual(result["personal_points"], 57)
        self.assertEqual(result["speed_points"], 15)
        rows[0]["latency_ms"] = 200
        self.assertEqual(protocol.score("live", rows)["p95_ms"], .5)
        rows[1]["latency_ms"] = 200
        result = protocol.score("live", rows)
        self.assertEqual(result["speed_points"], 0)
        self.assertEqual(result["total"], 52)

    def test_reject_invalid_rows(self):
        for key, value in (("confidence", float("nan")), ("latency_ms", float("inf")),
                           ("stable", 1), ("target", "paper"), ("prediction", "unknown")):
            rows = samples()
            rows[0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                protocol.score("live", rows)
        with self.assertRaises(ValueError):
            protocol.score("live", samples(n=19))

    def test_collect_rejects_altered_total(self):
        with TemporaryDirectory() as tmp, patch.object(grades, "ROOT", Path(tmp)):
            folder = Path(tmp) / "results" / "reports"
            folder.mkdir(parents=True)
            design = {"model_sha256": "a" * 64, "parameters": 36, "training": None,
                      "layers": [{"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                                  "stride": [1, 1], "padding": [0, 0]}]}
            report = protocol.make_report("s01", "a" * 64, samples(), design=design)
            name, raw = upload.checked_record(report)
            path = folder / Path(name).name
            path.write_bytes(raw)
            self.assertEqual(grades.collect()[0][-2], 75)
            path.write_bytes(raw.replace(b"75.00 / 100", b"100.00 / 100"))
            with redirect_stderr(StringIO()):
                self.assertEqual(grades.collect(), [])
