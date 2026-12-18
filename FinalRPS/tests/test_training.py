"""本机训练与导出回归测试，不接触实际照片、摄像头或模型。"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from torch import nn

from arena import capture, training
from arena.design import validate_design


class TrainingTests(unittest.TestCase):
    def setUp(self):
        logging = patch("builtins.print")
        logging.start()
        self.addCleanup(logging.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for module in (capture, training):
            change = patch.object(module, "ROOT", self.root)
            change.start()
            self.addCleanup(change.stop)

    def write_samples(self):
        for split, offset in (("train", 0), ("val", 1)):
            for index, label in enumerate(training.LABELS):
                folder = self.root / "data" / split / label
                folder.mkdir(parents=True)
                image = np.full((72, 106, 3), (0, index * 10, 100 + offset), dtype=np.uint8)
                cv2.imencode(".png", image)[1].tofile(folder / "手势.png")

    def test_real_data_requires_an_independent_validation_set(self):
        with self.assertRaisesRegex(ValueError, "capture.py"):
            training.load_data("0123")
        self.write_samples()
        data = training.load_data("0123")
        self.assertEqual(data.train[0].shape, (3, 3, 64, 64))
        self.assertAlmostEqual(float(data.train[0][0, 0, 0, 0]), 100 / 255)
        folder = self.root / "data"
        (folder / "val/rock/a.png").write_bytes((folder / "train/rock/手势.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "独立采集"):
            training.load_data("0123")

    def test_demo_and_failed_exports_preserve_real_model(self):
        self.write_samples()
        data = training.load_data("0123")
        net = nn.Sequential(nn.Conv2d(3, 2, 3), nn.ReLU(inplace=True),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2, 3))
        path = training.export(net, data)
        original = path.read_bytes()
        details = path.with_name("design.json").read_bytes()
        self.assertIsNone(json.loads(details)["training"])
        training.export(net, training.load_data("demo"))
        with self.assertRaises(ValueError):
            training.export(nn.Sequential(nn.Conv2d(3, 3, 3)), data)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(path.with_name("design.json").read_bytes(), details)
        self.assertEqual((self.root / "submissions/current.txt").read_text(), "0123\n")

    def test_training_summary_is_bound_to_export_and_keeps_only_numeric_details(self):
        class PrivateStudentLayer(nn.Module):
            def forward(self, x):
                return x

        self.write_samples()
        samples = training.load_data("0123")
        shared = nn.ReLU()
        model = nn.Sequential(
            nn.Conv2d(3, 6, 3, stride=2, padding=1, groups=3), shared, nn.MaxPool2d(2),
            nn.Dropout2d(0.2), nn.AdaptiveAvgPool2d(1), shared, PrivateStudentLayer(),
            nn.Flatten(), nn.Linear(6, 3),
        )
        model, scores = training.fit(model, samples, epochs=1, batch_size=3, lr=0.002)
        path = training.export(model, samples)
        digest = sha256(path.read_bytes()).hexdigest()
        design = json.loads(path.with_name("design.json").read_bytes())
        validate_design(design, digest)
        self.assertEqual(design["model_sha256"], digest)
        self.assertEqual(design["parameters"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(design["training"], {
            "epochs": 1, "batch_size": 3, "lr": 0.002, "optimizer": "Adam",
            "loss": "CrossEntropyLoss", "best_epoch": 1,
            "val_accuracy": (scores.argmax(1) == samples.val[1]).sum().item() / 3,
            "train_counts": [1, 1, 1], "val_counts": [1, 1, 1],
        })
        self.assertEqual(design["layers"], [
            {"type": "Conv2d", "in": 3, "out": 6, "kernel": [3, 3], "stride": [2, 2],
             "padding": [1, 1], "groups": 3},
            {"type": "ReLU"}, {"type": "MaxPool2d", "kernel": [2, 2], "stride": [2, 2]},
            {"type": "Dropout2d", "p": 0.2}, {"type": "AdaptiveAvgPool2d", "output": [1, 1]},
            {"type": "ReLU"}, {"type": "Other"}, {"type": "Flatten"},
            {"type": "Linear", "in": 6, "out": 3},
        ])
        with self.assertRaises(ValueError):
            validate_design(design, "0" * 64)
        for changes in ({"best_epoch": 2}, {"lr": float("inf")}, {"optimizer": "代码"},
                        {"val_counts": [1, 1]}, {"val_accuracy": True}, {"path": "data/"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_design({**design, "training": {**design["training"], **changes}}, digest)
        for changes in ({"type": "MyClass"}, {"type": "ReLU", "src": "code"},
                        {"type": "Dropout", "p": float("nan")},
                        {"type": "Linear", "in": True, "out": 3}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_design({**design, "layers": [*design["layers"], changes]}, digest)

    def test_capture_saves_only_central_square_on_request(self):
        frame = np.zeros((64, 128, 3), dtype=np.uint8)
        frame[:, 32:96] = (80, 140, 220)
        with (patch.object(cv2, "VideoCapture") as camera,
              patch.object(cv2, "waitKey", side_effect=map(ord, "2 q")),
              patch.object(cv2, "getWindowProperty", return_value=1),
              patch.object(cv2, "imshow"), patch.object(cv2, "destroyAllWindows")):
            camera.return_value.read.return_value = (True, frame)
            capture.capture("val", 0)
            camera.return_value.release.assert_called_once()
        saved, = self.root.rglob("*.jpg")
        self.assertEqual(saved.parent, self.root / "data/val/paper")
        restored = cv2.imdecode(np.fromfile(saved, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_allclose(restored, frame[:, 32:96], atol=2)
