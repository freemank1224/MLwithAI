"""本机训练与导出回归测试，不接触实际照片、摄像头或模型。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from torch import nn

from arena import capture, training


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
        training.export(net, training.load_data("demo"))
        with self.assertRaises(ValueError):
            training.export(nn.Sequential(nn.Conv2d(3, 3, 3)), data)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual((self.root / "submissions/current.txt").read_text(), "0123\n")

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
