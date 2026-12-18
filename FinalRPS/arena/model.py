"""训练、摄像头与作业评测共用的预处理和推理接口。"""
from dataclasses import dataclass
import hashlib
from math import prod
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import onnx
from onnx import TensorProto
import onnxruntime as ort

from .design import validate_design
from .protocol import LABELS, ROOT, check_student_id


def center_square(frame: np.ndarray) -> np.ndarray:
    """返回非镜像的中央正方形视图，保留原始 BGR 颜色顺序。"""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size:
        raise ValueError("需要非空的 uint8 BGR 三通道图像。")
    h, w = frame.shape[:2]
    side = min(h, w)
    y, x = (h - side) // 2, (w - side) // 2
    return frame[y:y + side, x:x + side]


def preprocess(frame: np.ndarray) -> np.ndarray:
    image = cv2.resize(center_square(frame), (64, 64), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def _check_tensor(tensor):
    if tensor.data_location != TensorProto.DEFAULT or tensor.external_data:
        raise ValueError("模型不能引用外部数据，请导出单个 ONNX 文件。")
    if tensor.data_type not in (TensorProto.FLOAT, TensorProto.INT64, TensorProto.INT32,
                                TensorProto.BOOL, TensorProto.FLOAT16, TensorProto.DOUBLE):
        raise ValueError("仅接受浮点、整数和布尔型 CNN 参数。")


def _check_graph(model):
    graph = model.graph
    if [(o.domain, o.version) for o in model.opset_import] != [("", 17)]:
        raise ValueError("请使用标准 ONNX opset 17。")
    if model.functions or model.training_info or graph.sparse_initializer:
        raise ValueError("不支持自定义函数、训练图或稀疏参数。")
    for tensor in graph.initializer:
        _check_tensor(tensor)
    for node in graph.node:
        if node.domain:
            raise ValueError("不支持自定义算子。")
        for attr in node.attribute:
            if (attr.HasField("g") or attr.graphs or attr.HasField("sparse_tensor")
                    or attr.sparse_tensors):
                raise ValueError("不支持子图或稀疏参数。")
            if attr.HasField("t"):
                _check_tensor(attr.t)
            for tensor in attr.tensors:
                _check_tensor(tensor)

    onnx.checker.check_model(model)
    if ([x.name for x in graph.input] != ["image"]
            or [x.name for x in graph.output] != ["logits", "features"]):
        raise ValueError("需要单输入 image 和双输出 logits、features。")
    shapes = []
    for value in [*graph.input, *graph.output]:
        spec = value.type.tensor_type
        if spec.elem_type != TensorProto.FLOAT:
            raise ValueError("模型输入、输出须为 float32。")
        shapes.append(tuple(dim.dim_value for dim in spec.shape.dim))
    image, logits, features = shapes
    if image != (1, 3, 64, 64) or logits != (1, 3):
        raise ValueError("请固定 image 为 [1,3,64,64]、logits 为 [1,3]。")
    if not (len(features) == 4 and features[0] == 1 and 1 <= features[1] <= 4
            and all(1 <= dim <= 64 for dim in features[2:])):
        raise ValueError("features 须为静态 [1,C,H,W]，1≤C≤4，1≤H,W≤64。")

    # 检查特征图的来源，避免用常量图占位。只能证明图上的连接关系。
    source = {out: node for node in graph.node for out in node.output}
    name = "features"
    while name in source and source[name].op_type in ("Identity", "Slice"):
        name = source[name].input[0]
    upstream = {"logits"}
    for node in reversed(graph.node):
        if upstream.intersection(node.output):
            upstream.update(node.input)
    downstream = {"image"}
    for node in graph.node:
        if downstream.intersection(node.input):
            downstream.update(node.output)
    classification = upstream & downstream
    if name not in source or source[name].op_type != "Conv" or name not in classification:
        raise ValueError("features 必须取自分类路径中的 Conv 原始输出或其切片。")
    return features, classification


_SIMPLE_OPS = {
    "Relu": "ReLU", "LeakyRelu": "LeakyReLU", "PRelu": "PReLU", "Elu": "ELU",
    "HardSwish": "Hardswish", "Sigmoid": "Sigmoid", "Tanh": "Tanh", "Softmax": "Softmax",
    "BatchNormalization": "BatchNorm2d", "LayerNormalization": "LayerNorm",
    "Flatten": "Flatten", "Identity": "Identity",
}


def _onnx_layer(node, shapes):
    """只返回固定类型与数值，忽略节点名、文档、路径等自定义文本。"""
    op = node.op_type
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    weights = shapes.get(node.input[1], []) if len(node.input) > 1 else []
    stride = attrs.get("strides", [1, 1])
    if op == "Conv" and len(weights) == 4:
        out_channels, per_group, height, width = weights
        groups = attrs.get("group", 1)
        dilation = attrs.get("dilations", [1, 1])
        kernel = [height, width]
        padding = attrs.get("pads", [0, 0])[:2]
        auto = attrs.get("auto_pad")
        if auto in (b"SAME_UPPER", b"SAME_LOWER"):
            spatial = shapes.get(node.input[0], [1, 1])[-2:]
            padding = [(max(0, d * (k - 1) - (size - 1) % s) + (auto == b"SAME_LOWER")) // 2
                       for k, d, size, s in zip(kernel, dilation, spatial, stride)]
        layer = {"type": "Conv2d", "in": per_group * groups, "out": out_channels,
                 "kernel": kernel, "stride": stride, "padding": padding}
        if groups != 1:
            layer["groups"] = groups
        if dilation != [1, 1]:
            layer["dilation"] = dilation
        return layer
    if op in ("Gemm", "MatMul") and len(weights) == 2:
        inputs, outputs = reversed(weights) if attrs.get("transB") else weights
        return {"type": "Linear", "in": inputs, "out": outputs}
    if op in ("MaxPool", "AveragePool") and len(attrs["kernel_shape"]) == 2:
        return {"type": "MaxPool2d" if op == "MaxPool" else "AvgPool2d",
                "kernel": attrs["kernel_shape"], "stride": stride}
    if op in ("GlobalMaxPool", "GlobalAveragePool"):
        return {"type": "AdaptiveMaxPool2d" if op == "GlobalMaxPool" else "AdaptiveAvgPool2d",
                "output": [1, 1]}
    return {"type": _SIMPLE_OPS.get(op, "Other")}


def _onnx_design(graph, classification, sha256):
    """旧模型只保留推理结构。参数量按浮点初始化张量统计，不推断训练配置。"""
    floats = (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE)
    parameters = sum(prod(t.dims) for t in graph.initializer if t.data_type in floats)
    shapes = {t.name: list(t.dims) for t in graph.initializer}
    for value in [*graph.input, *graph.value_info]:
        dims = [d.dim_value for d in value.type.tensor_type.shape.dim]
        if dims and all(dims):
            shapes[value.name] = dims
    layers = []
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    shapes[node.output[0]] = list(attr.t.dims)
        elif node.op_type == "Identity" and node.input[0] in shapes:
            shapes[node.output[0]] = shapes[node.input[0]]
        if classification.intersection(node.output):
            layers.append(_onnx_layer(node, shapes))
    design = {"model_sha256": sha256, "parameters": parameters, "training": None, "layers": layers}
    validate_design(design, sha256)
    return design


@dataclass(frozen=True)
class Prediction:
    label: str
    probs: tuple[float, float, float]
    features: np.ndarray
    elapsed_ms: float


class Predictor:
    def __init__(self, path: Path):
        limit = 16 * 1024 * 1024
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("找不到模型或使用了符号链接，请从 Notebook 导出普通 ONNX 文件。")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if not data or len(data) > limit:
            raise ValueError("模型文件为空或超出 16 MiB。")
        self.sha256 = hashlib.sha256(data).hexdigest()
        try:
            # 从内存解析，校验、哈希和推理使用同一份内容，不从模型目录加载数据。
            model = onnx.load_model_from_string(data)
            self._feature_shape, classification = _check_graph(model)
            self.design = _onnx_design(model.graph, classification, self.sha256)
            ort.disable_telemetry_events()
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self._session = ort.InferenceSession(
                data, sess_options=options, providers=["CPUExecutionProvider"]
            )
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("无法解析或运行模型，请使用课程 Notebook 重新导出。") from exc

    def predict(self, frame: np.ndarray) -> Prediction:
        start = perf_counter_ns()
        inputs = {"image": preprocess(frame)}
        try:
            logits, features = self._session.run(["logits", "features"], inputs)
        except Exception as exc:
            raise ValueError("模型推理失败，请核对输入输出和导出版本。") from exc
        if logits.shape != (1, 3) or features.shape != self._feature_shape:
            raise ValueError("实际输出形状与声明不一致。")
        if not np.isfinite(logits).all() or not np.isfinite(features).all():
            raise ValueError("模型输出存在 NaN 或无穷值，请检查训练过程。")
        scores = logits[0].astype(np.float64)
        weights = np.exp(scores - scores.max())
        probs = tuple(float(p) for p in weights / weights.sum())
        label = LABELS[int(scores.argmax())]
        elapsed = (perf_counter_ns() - start) / 1e6
        return Prediction(label, probs, features[0], elapsed)


def _samples(directory: Path, stage: str):
    samples = []
    counts = []
    for label in LABELS:
        folder = directory / stage / label
        if not folder.is_dir():
            raise ValueError(f"缺少盲测目录 {stage}/{label}。")
        files = [p for p in folder.iterdir()
                 if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
        counts.append(len(files))
        if not 1 <= len(files) <= 100 or counts[0] != len(files):
            raise ValueError(f"{stage} 每类应有相同数量的图片，每类 1 至 100 张。")
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).digest()
            samples.append((digest, label, path))
    # 按内容排列，打散类别，重命名、复制到另一台机器不会改变顺序。
    return sorted(samples)


def _read_image(stage, target, digest, path):
    content = path.read_bytes()
    if hashlib.sha256(content).digest() != digest:
        raise ValueError("盲测图片在评测时发生变化，请重新开始。")
    try:
        frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR) if content else None
    except cv2.error:
        frame = None
    if frame is None:
        raise ValueError(f"{stage}/{target} 有无法读取的图片。")
    return frame


def evaluate_photos(predictor):
    """只读学生的三个验证目录，无需摄像头。"""
    data = []
    for label in LABELS:
        files = sorted(p for p in (ROOT / "data" / "val" / label).glob("*")
                       if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not files:
            raise ValueError(f"请先准备 data/val/{label} 下的验证照片。")
        data.extend((label, p) for p in files)
    if len(data) > 600:
        raise ValueError("个人测试最多使用 600 张验证照片。")
    for _ in range(5):
        predictor.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    rows = []
    for label, path in data:
        content = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR) if content else None
        if image is None:
            raise ValueError(f"无法解码验证照片 {path}")
        pred = predictor.predict(image)
        rows.append(dict(stage="photos", target=label, prediction=pred.label, stable=True,
                         latency_ms=pred.elapsed_ms, confidence=max(pred.probs)))
    return rows
