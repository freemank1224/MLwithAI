"""训练端和报告审核端共用的模型设计字段。审核不需要 PyTorch 或 ONNX。"""
import math

from .protocol import LABELS, check_hash, check_keys


SIMPLE_LAYERS = (
    "ReLU", "ReLU6", "LeakyReLU", "PReLU", "ELU", "GELU", "SiLU", "Hardswish",
    "Sigmoid", "Tanh", "Softmax", "BatchNorm2d", "BatchNorm1d", "GroupNorm",
    "LayerNorm", "Flatten", "Identity",
)


def _integer(value, minimum=1):
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError("设计记录中的整数超出范围。")


def _vector(values, length=2, minimum=1):
    if type(values) is not list or len(values) != length:
        raise ValueError("设计记录中的尺寸或样本数格式错误。")
    for value in values:
        _integer(value, minimum)


def _probability(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("比例必须介于 0 与 1 之间。")


def _validate_training(stats):
    check_keys(stats, "epochs batch_size lr optimizer loss best_epoch val_accuracy train_counts val_counts")
    for key in ("epochs", "batch_size", "best_epoch"):
        _integer(stats[key])
    if stats["best_epoch"] > stats["epochs"]:
        raise ValueError("最佳轮次不能超过总轮数。")
    lr = stats["lr"]
    if type(lr) not in (int, float) or not 0 < lr < math.inf:
        raise ValueError("学习率应为正的有限数值。")
    if stats["optimizer"] != "Adam" or stats["loss"] != "CrossEntropyLoss":
        raise ValueError("训练记录与课程训练接口不符。")
    _probability(stats["val_accuracy"])
    for key in ("train_counts", "val_counts"):
        _vector(stats[key], len(LABELS))


def _validate_layer(layer):
    if type(layer) is not dict or type(layer.get("type")) is not str:
        raise ValueError("无效的网络层。")
    kind = layer["type"]
    if kind == "Conv2d":
        fields = "type in out kernel stride padding"
        if "groups" in layer:
            _integer(layer["groups"])
            fields += " groups"
        if "dilation" in layer:
            _vector(layer["dilation"])
            fields += " dilation"
        check_keys(layer, fields)
        _vector(layer["padding"], minimum=0)
    elif kind in ("MaxPool2d", "AvgPool2d"):
        check_keys(layer, "type kernel stride")
    elif kind in ("AdaptiveMaxPool2d", "AdaptiveAvgPool2d"):
        check_keys(layer, "type output")
        _vector(layer["output"])
    elif kind in ("Dropout", "Dropout2d"):
        check_keys(layer, "type p")
        _probability(layer["p"])
    elif kind == "Linear":
        check_keys(layer, "type in out")
    elif kind in SIMPLE_LAYERS or kind == "Other":
        check_keys(layer, "type")
    else:
        raise ValueError("设计记录中出现未知的层类型。")
    if kind in ("Conv2d", "Linear"):
        _integer(layer["in"])
        _integer(layer["out"])
    if kind in ("Conv2d", "MaxPool2d", "AvgPool2d"):
        _vector(layer["kernel"])
        _vector(layer["stride"])


def validate_design(design: dict, model_sha256: str) -> None:
    """仅允许规定字段、枚举以及数值，不接受源码、类名、路径或自由文本。"""
    check_keys(design, "model_sha256 parameters training layers")
    check_hash(design["model_sha256"])
    if design["model_sha256"] != model_sha256:
        raise ValueError("设计记录与模型摘要不符，请重新导出。")
    _integer(design["parameters"], minimum=0)
    if design["training"] is not None:
        _validate_training(design["training"])
    layers = design["layers"]
    if type(layers) is not list or not 1 <= len(layers) <= 512:
        raise ValueError("设计记录应包含 1 至 512 个网络层。")
    for layer in layers:
        _validate_layer(layer)
    if not any(layer["type"] == "Conv2d" for layer in layers):
        raise ValueError("设计记录中应有卷积层。")
