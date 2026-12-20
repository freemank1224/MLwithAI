"""在临时目录中用颜色分类 CNN 核验真实 ONNX 推理和盲测。"""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arena.design import validate_design
from arena.model import LABELS, Predictor, preprocess
from arena import fixed, freeze, protocol


def _evaluate(predictor):
    # 测试目录仅含合成图和模型。构造匹配的个人成绩，单独隔离课程源码检查。
    rows = [dict(stage="photos", target=t, prediction=t, confidence=.95, latency_ms=.5,
                 stable=True) for t in LABELS]
    training = dict(epochs=1, best_epoch=1, val_accuracy=1.0, train_counts=[5] * 3,
                    val_counts=[1] * 3, batch_size=3, lr=.001, optimizer="Adam", loss="CrossEntropyLoss")
    record = protocol.make_report("s1", predictor.sha256, rows, {"status": "pending"},
                                  mode="photos", design=dict(predictor.design, training=training))
    with patch.object(fixed, "verify_course"):
        return fixed.evaluate_fixed(predictor, record)


def _cnn():
    # 1x1 恒等卷积后取 RGB 各通道均值，红、绿、蓝分别对应三个类别。
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 64, 64])
    features = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3, 64, 64])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])
    weights = numpy_helper.from_array(np.eye(3, dtype=np.float32)[:, :, None, None], "W")
    graph = helper.make_graph([
        helper.make_node("Conv", ["image", "W"], ["features"]),
        helper.make_node("GlobalAveragePool", ["features"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["logits"]),
    ], "rgb", [image], [logits, features], [weights])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


class ModelTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.path = self.directory / "model.onnx"
        self.model = _cnn()

    def load(self):
        self.path.write_bytes(self.model.SerializeToString())
        return Predictor(self.path)

    def test_crop_rgb_and_prediction(self):
        frame = np.zeros((64, 96, 3), np.uint8)
        frame[:, :16] = frame[:, 80:] = [255, 255, 255]
        frame[:, 16:48] = [0, 0, 255]
        image = preprocess(frame)
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(image.shape, (1, 3, 64, 64))
        self.assertTrue((image[0, 0, :, :32] == 1).all())
        self.assertEqual(image.sum(), 64 * 32)
        predictor = self.load()
        self.assertEqual(predictor.sha256, hashlib.sha256(self.path.read_bytes()).hexdigest())
        result = predictor.predict(frame)
        self.assertEqual(result.label, "rock")
        self.assertAlmostEqual(sum(result.probs), 1)
        self.assertGreater(result.elapsed_ms, 0)
        np.testing.assert_array_equal(result.features, image[0])

    def test_legacy_design_from_onnx_without_sidecar(self):
        predictor = self.load()
        validate_design(predictor.design, predictor.sha256)
        self.assertEqual(predictor.design, {
            "model_sha256": predictor.sha256, "parameters": 9, "training": None,
            "layers": [
                {"type": "Conv2d", "in": 3, "out": 3, "kernel": [1, 1],
                 "stride": [1, 1], "padding": [0, 0]},
                {"type": "AdaptiveAvgPool2d", "output": [1, 1]},
                {"type": "Flatten"},
            ],
        })

    def test_legacy_design_excludes_feature_branch_and_private_names(self):
        tensors = [
            numpy_helper.from_array(np.ones((6, 1, 3, 3), np.float32), "private_filters"),
            numpy_helper.from_array(np.ones((3, 6), np.float32), "private_weights"),
            numpy_helper.from_array(np.ones(3, np.float32), "bias"),
            numpy_helper.from_array(np.array([0], np.int64), "starts"),
            numpy_helper.from_array(np.array([4], np.int64), "ends"),
            numpy_helper.from_array(np.array([1], np.int64), "axes"),
        ]
        nodes = [
            helper.make_node("Conv", ["image", "private_filters"], ["conv"], name="private_layer",
                             group=3, dilations=[2, 2], strides=[2, 2], pads=[2] * 4),
            helper.make_node("Slice", ["conv", "starts", "ends", "axes"], ["features"]),
            helper.make_node("Relu", ["conv"], ["relu"]),
            helper.make_node("MaxPool", ["relu"], ["pool"], kernel_shape=[2, 2], strides=[2, 2]),
            helper.make_node("GlobalAveragePool", ["pool"], ["avg"]),
            helper.make_node("Flatten", ["avg"], ["flat"]),
            helper.make_node("Gemm", ["flat", "private_weights", "bias"], ["logits"], transB=1),
        ]
        features = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 4, 32, 32])
        graph = helper.make_graph(nodes, "private_graph", self.model.graph.input,
                                  [self.model.graph.output[0], features], tensors)
        self.model.graph.CopyFrom(graph)
        predictor = self.load()
        self.assertEqual(predictor.design["parameters"], 54 + 18 + 3)
        self.assertNotIn("private", str(predictor.design))
        self.assertEqual(predictor.design["layers"], [
            {"type": "Conv2d", "in": 3, "out": 6, "kernel": [3, 3], "stride": [2, 2],
             "padding": [2, 2], "groups": 3, "dilation": [2, 2]},
            {"type": "ReLU"},
            {"type": "MaxPool2d", "kernel": [2, 2], "stride": [2, 2]},
            {"type": "AdaptiveAvgPool2d", "output": [1, 1]},
            {"type": "Flatten"},
            {"type": "Linear", "in": 6, "out": 3},
        ])

    def test_external_data_rejected_before_runtime(self):
        weight = self.model.graph.initializer[0]
        onnx.external_data_helper.set_external_data(weight, location="parameters.bin")
        weight.ClearField("raw_data")
        with patch("arena.model.ort.InferenceSession") as runtime:
            with self.assertRaisesRegex(ValueError, "外部数据"):
                self.load()
            runtime.assert_not_called()

    def test_reject_unreadable_and_oversize_model(self):
        self.path.write_bytes(b"not an ONNX file")
        with self.assertRaises(ValueError):
            Predictor(self.path)
        with self.path.open("wb") as stream:
            stream.truncate(16 * 1024 * 1024 + 1)
        with self.assertRaisesRegex(ValueError, "16 MiB"):
            Predictor(self.path)

    def test_require_fixed_shapes_and_real_features(self):
        self.model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
        with self.assertRaisesRegex(ValueError, "固定"):
            self.load()
        self.model = _cnn()
        self.model.graph.node[1].input[0] = "image"
        with self.assertRaisesRegex(ValueError, "Conv"):
            self.load()

    def test_reject_nonfinite_predictions(self):
        weights = np.full((3, 3, 1, 1), np.nan, np.float32)
        self.model.graph.initializer[0].CopyFrom(numpy_helper.from_array(weights, "W"))
        with self.assertRaisesRegex(ValueError, "NaN"):
            self.load().predict(np.ones((64, 64, 3), np.uint8))

    def _photos(self, extension=".PNG", *, noise=False, directory=None):
        rng = np.random.default_rng(2026)
        for stage in ("normal", "hard"):
            for index, label in enumerate(LABELS):
                folder = (directory or self.directory) / stage / label
                folder.mkdir(parents=True)
                frame = np.zeros((32, 48, 3), np.uint8)
                if noise:
                    frame = rng.integers(0, 80, (96, 128, 3), np.uint8)
                frame[..., 2 - index] = 255
                data = cv2.imencode(extension.lower(), frame)[1]
                (folder / f"手势{extension}").write_bytes(data.tobytes())

    def test_webp_source_and_smaller_package_with_same_labels(self):
        original = self.directory / "original"
        compact = self.directory / "compact"
        predictor = self.load()
        for root in (original, compact):
            self._photos(".WeBP", noise=True, directory=root / "hidden")
            with patch.object(fixed, "ROOT", root), patch.object(freeze, "ROOT", root):
                freeze.prepare(webp=root == compact)
                _, frames, labels, split = fixed.load_fixed()
                self.assertEqual(frames.shape, (6, 64, 64, 3))
                self.assertFalse(frames.flags.writeable)
                self.assertEqual(split, 3)
                if root == original:
                    expected_labels = labels
                else:
                    np.testing.assert_array_equal(labels, expected_labels)
                result = _evaluate(predictor)
                self.assertEqual(result["correct"], 6)
                with patch.dict(sys.modules, {"cv2": None}):
                    fixed.verify_fixed(result)
        package = compact / "fixed.npz"
        self.assertLess(package.stat().st_size, (original / "fixed.npz").stat().st_size)
        with patch.object(fixed, "ROOT", compact):
            package.chmod(0o600)
            package.write_bytes(b"replaced")
            self.assertEqual(_evaluate(predictor)["status"], "invalid")

    def test_invalid_webp_payload_does_not_reach_predictor(self):
        package = self.directory / "fixed.npz"
        pin = self.directory / "fixed.sha256"
        predictor = self.load()
        with patch.object(fixed, "ROOT", self.directory), patch.object(predictor, "predict") as run:
            for lengths in ([3, 2], [3, 3]):
                np.savez_compressed(package, labels=np.array([0, 1], np.uint8), normal_count=1,
                                    webp=np.zeros(6, np.uint8), lengths=np.array(lengths, np.int32))
                pin.write_text(hashlib.sha256(package.read_bytes()).hexdigest())
                self.assertEqual(_evaluate(predictor)["status"], "invalid")
            run.assert_not_called()

    def test_grade_fixed_set_and_detect_changed_file(self):
        self._photos()
        predictor = self.load()
        with patch.object(fixed, "ROOT", self.directory), patch.object(freeze, "ROOT", self.directory):
            for stage in ("normal", "hard"):
                (self.directory / "hidden").mkdir(exist_ok=True)
                (self.directory / stage).rename(self.directory / "hidden" / stage)
            self.assertEqual(_evaluate(predictor)["status"], "missing")
            freeze.prepare()
            with self.assertRaises(ValueError):
                freeze.prepare()
            result = _evaluate(predictor)
            self.assertEqual(result["count"], 6)
            self.assertEqual(result["correct"], 6)
            self.assertEqual(result["normal_correct"], 3)
            self.assertEqual(result["hard_correct"], 3)
            fixed.verify_fixed(result)
            self.assertFalse(fixed.load_fixed()[1].flags.writeable)
            file = self.directory / "fixed.npz"
            file.chmod(0o600)
            file.write_bytes(b"tampered")
            with patch.object(predictor, "predict") as run:
                self.assertEqual(_evaluate(predictor)["status"], "invalid")
                run.assert_not_called()

    def test_bad_teacher_images(self):
        with patch.object(freeze, "ROOT", self.directory):
            with self.assertRaisesRegex(ValueError, "缺少"):
                freeze.prepare()
            self._photos()
            (self.directory / "hidden").mkdir()
            (self.directory / "normal").rename(self.directory / "hidden/normal")
            path = self.directory / "hidden/normal/rock/手势.PNG"
            path.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "无法读取"):
                freeze.prepare()
            path.unlink()
            with self.assertRaisesRegex(ValueError, "相同数量"):
                freeze.prepare()
