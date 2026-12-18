"""报告必须同时便于阅读和独立核分。可在只安装了标准库的 CI 上运行。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from arena import fixed, protocol
from arena.report import filename, parse_report, read_report, render_report


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.design = {
            "model_sha256": "b" * 64, "parameters": 12345,
            "layers": [
                {"type": "Conv2d", "in": 3, "out": 12, "kernel": [3, 3], "stride": [1, 1],
                 "padding": [1, 1], "groups": 3, "dilation": [2, 2]},
                {"type": "ReLU"}, {"type": "Dropout", "p": .25},
                {"type": "AdaptiveAvgPool2d", "output": [1, 1]}, {"type": "Flatten"},
                {"type": "Linear", "in": 12, "out": 3},
            ],
            "training": {"epochs": 5, "best_epoch": 3, "val_accuracy": .875,
                         "train_counts": [10, 20, 30], "val_counts": [2, 3, 3],
                         "batch_size": 8, "lr": .003, "optimizer": "Adam", "loss": "CrossEntropyLoss"},
        }
        rows = [dict(stage="photos", target=t, prediction=t, confidence=.90, latency_ms=.50,
                     stable=True) for t in protocol.LABELS]
        rows[2].update(prediction="paper", confidence=.95)
        self.report = protocol.make_report("s007", "b" * 64, rows, mode="photos", design=self.design)

    def test_single_readable_report_and_round_trip(self):
        raw = render_report(self.report)
        self.assertEqual(parse_report(raw), self.report)
        self.assertEqual(filename("s007"), "RPS-S007.md")
        with self.assertRaises(ValueError):
            filename("../S007")
        visible = raw.decode().split("<details>")[0]
        for part in ("55.00 / 100", "12,345", "Conv2d", "分组 3", "丢弃概率 25.0%",
                     "Adam", "0.003", "第 3 轮", "87.50%", "10 | 20 | 30 | 60",
                     "个人验证照片命中 2/3", "剪刀 | 0 | 1 | 0", "95.0%", "最高 75 分"):
            self.assertIn(part, visible)

    def test_reject_edited_body_score_extra_text_and_raw_json(self):
        raw = render_report(self.report)
        for tampered in (raw.replace(b"55.00 / 100", b"99.00 / 100"),
                         raw.replace(b'"total":55.0', b'"total":99.0'),
                         raw.replace(b"Conv2d", b"FakeLayer", 1),
                         raw + b"extra", b"<img src=x>" + raw, protocol.canonical(self.report)):
            with self.assertRaises(ValueError):
                parse_report(tampered)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / filename("s007")
            path.write_bytes(raw.replace(b"\n", b"\r\n"))
            self.assertEqual(read_report(path), self.report)

    def test_no_custom_text_or_inconsistent_model(self):
        for obj, field, value in [
            (self.design, "model_sha256", "a" * 64), (self.design, "notes", "PRIVATE"),
            (self.design["layers"][1], "type", "arbitrary text"),
            (self.design["training"], "optimizer", "private data"),
            (self.report, "design", None),
        ]:
            with self.subTest(field=field), patch.dict(obj, {field: value}), self.assertRaises(ValueError):
                render_report(self.report)
        self.design["training"] = None
        self.assertIn("训练设置和验证成绩未知", render_report(self.report).decode())

    def test_live_and_fixed_summary(self):
        rows = [dict(stage=stage, target=t, prediction=t, confidence=.9, latency_ms=1.0, stable=True)
                for stage in ("normal", "speed") for t in (protocol.LABELS * 7)[:20]]
        rows[0]["stable"] = False
        rows[-1]["latency_ms"] = 151
        labels = [0, 1, 2] * 2
        with patch.object(fixed, "load_fixed", return_value=("a" * 64, None, labels, 3)):
            hidden = fixed._summary("a" * 64, labels, 3, "012011")
            report = protocol.make_report("S007", "b" * 64, rows, hidden, design=self.design)
            raw = render_report(report)
            self.assertEqual(parse_report(raw), report)
            for part in ("常规命中 19/20，极速命中 19/20", "普通 3/3，困难 2/3",
                         "分类全部正确", "1 次未连续稳定识别", "1 次超过 150 毫秒"):
                self.assertIn(part, raw.decode())
            with self.assertRaises(ValueError):
                parse_report(raw.replace(b'"predictions":"012011"', b'"predictions":"012012"'))
