"""train.ipynb 的公共适配层。所有输入沿用摄像头和评分端的预处理。"""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .design import SIMPLE_LAYERS, validate_design
from .model import LABELS, ROOT, Predictor, check_student_id, preprocess
from .protocol import canonical


@dataclass
class Samples:
    student_id: str
    train: tuple[torch.Tensor, torch.Tensor]
    val: tuple[torch.Tensor, torch.Tensor]


def _demo_images(index, split):
    """可离线检查接口的几何形状，与真实手势无关。"""
    rng = np.random.default_rng(index + (0 if split == "train" else 100))
    for _ in range(48 if split == "train" else 12):
        frame = rng.integers(0, 60, size=(64, 64, 3), dtype=np.uint8)
        x, y = rng.integers(26, 38, size=2)
        color = tuple(map(int, rng.integers(155, 255, size=3)))
        if index == 0:
            cv2.circle(frame, (x, y), 12, color, -1)
        elif index == 1:
            cv2.rectangle(frame, (x - 16, y - 20), (x + 16, y + 20), color, -1)
        else:
            for dx in (-13, 13):
                cv2.line(frame, (x - dx, y - 17), (x + dx, y + 17), color, 5)
        yield frame


def _photos(folder):
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and path.is_file():
            blob = np.fromfile(path, dtype=np.uint8)
            frame = cv2.imdecode(blob, cv2.IMREAD_COLOR) if blob.size else None
            if frame is None:
                raise ValueError(f"无法解码图片 {path}")
            yield frame


def load_data(student_id: str) -> Samples:
    student_id = check_student_id(student_id)
    if student_id.lower() == "demo" and student_id != "demo":
        raise ValueError("演示模式请用小写的 demo，交作业请填入课程代号。")
    demo = student_id == "demo"
    if demo:
        print("演示模式 · 用几何图形检查训练流程，不能用于识别手势或交作业。")
    splits = {}
    train_hashes = set()
    for split in ("train", "val"):
        images, targets = [], []
        for index, label in enumerate(LABELS):
            folder = ROOT / "data" / split / label
            frames = _demo_images(index, split) if demo else _photos(folder)
            start = len(images)
            for frame in frames:
                image = preprocess(frame)[0]
                key = sha256(image.tobytes()).digest()
                if split == "train":
                    train_hashes.add(key)
                elif key in train_hashes:
                    raise ValueError(f"{folder} 中有与训练集相同的图片，请独立采集验证集。")
                images.append(image)
                targets.append(index)
            if len(images) == start:
                raise ValueError(f"{folder} 缺少图片，请运行 python arena/capture.py --split {split}")
        print(split, dict(zip(LABELS, np.bincount(targets).tolist())))
        splits[split] = torch.from_numpy(np.stack(images)), torch.tensor(targets)
    return Samples(student_id, **splits)


def fit(model, data: Samples, *, epochs, batch_size, lr):
    """训练后恢复验证集准确率最高的一轮。同分时保留交叉熵较低者。"""
    if min(epochs, batch_size, lr) <= 0:
        raise ValueError("轮数、批大小和学习率都应大于零。")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备", device, "· 参数量", sum(p.numel() for p in model.parameters()))
    model.to(device)
    batches = DataLoader(TensorDataset(*data.train), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best = None
    val_x, val_y = data.val
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            if logits.shape != (len(x), len(LABELS)):
                raise ValueError("CNN 必须为每张图输出三个原始分数，形状 [N, 3]。")
            loss = loss_fn(logits, y.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
        model.eval()
        with torch.no_grad():
            scores = torch.cat([model(x.to(device)).cpu() for x in val_x.split(batch_size)])
        accuracy = (scores.argmax(1) == val_y).sum().item() / len(val_y)
        val_loss = loss_fn(scores, val_y).item()
        if not np.isfinite(val_loss):
            raise ValueError("验证损失异常，请检查数据或减小学习率。")
        print(f"第 {epoch:2d} 轮 · 训练损失 {total_loss / len(data.train[0]):.3f}"
              f" · 验证损失 {val_loss:.3f} · 验证准确率 {accuracy:.1%}")
        if best is None or (accuracy, -val_loss) > best:
            best = (accuracy, -val_loss)
            best_epoch = epoch
            weights = deepcopy(model.state_dict())
            best_scores = scores
    print("恢复第", best_epoch, "轮的权重")
    model.load_state_dict(weights)
    # 保留本次真实训练参数，导出时不读取可能已改动的 Notebook 全局变量。
    model._rps_training = {
        "epochs": int(epochs), "batch_size": batches.batch_size,
        "lr": float(optimizer.param_groups[0]["lr"]),
        "optimizer": "Adam", "loss": "CrossEntropyLoss",
        "best_epoch": best_epoch, "val_accuracy": best[0],
        "train_counts": torch.bincount(data.train[1], minlength=len(LABELS)).tolist(),
        "val_counts": torch.bincount(val_y, minlength=len(LABELS)).tolist(),
    }
    return model.cpu(), best_scores


def _pair(value):
    return list(map(int, value)) if isinstance(value, (list, tuple)) else [int(value)] * 2


def _layer_info(layer, output):
    """只提取规定的数字和类型，不序列化自定义类名、模块名或 repr。"""
    if isinstance(layer, nn.Conv2d):
        kernel, dilation = _pair(layer.kernel_size), _pair(layer.dilation)
        padding = layer.padding
        if padding == "same":
            padding = [d * (k - 1) // 2 for k, d in zip(kernel, dilation)]
        elif padding == "valid":
            padding = [0, 0]
        info = {"type": "Conv2d", "in": int(layer.in_channels), "out": int(layer.out_channels),
                "kernel": kernel, "stride": _pair(layer.stride), "padding": _pair(padding)}
        if layer.groups != 1:
            info["groups"] = int(layer.groups)
        if dilation != [1, 1]:
            info["dilation"] = dilation
        return info
    if isinstance(layer, nn.Linear):
        return {"type": "Linear", "in": int(layer.in_features), "out": int(layer.out_features)}
    if isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d)):
        kind = "MaxPool2d" if isinstance(layer, nn.MaxPool2d) else "AvgPool2d"
        return {"type": kind, "kernel": _pair(layer.kernel_size), "stride": _pair(layer.stride)}
    if isinstance(layer, (nn.AdaptiveMaxPool2d, nn.AdaptiveAvgPool2d)):
        kind = "AdaptiveMaxPool2d" if isinstance(layer, nn.AdaptiveMaxPool2d) else "AdaptiveAvgPool2d"
        values = output[0] if isinstance(output, tuple) else output
        return {"type": kind, "output": list(values.shape[-2:])}
    if isinstance(layer, (nn.Dropout, nn.Dropout2d)):
        kind = "Dropout2d" if isinstance(layer, nn.Dropout2d) else "Dropout"
        return {"type": kind, "p": float(layer.p)}
    return {"type": next((name for name in SIMPLE_LAYERS if isinstance(layer, getattr(nn, name))), "Other")}


def _design(model, image, model_sha256):
    # 按调用顺序记录叶子模块，自动排除未使用的层，共享层每次调用都记录。
    layers = []

    def record(layer, inputs, output):
        layers.append(_layer_info(layer, output))

    with ExitStack() as hooks:
        for layer in model.modules():
            if next(layer.children(), None) is None:
                hooks.enter_context(layer.register_forward_hook(record))
        model(image)
    design = {
        "model_sha256": model_sha256,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training": getattr(model, "_rps_training", None),
        "layers": layers,
    }
    validate_design(design, model_sha256)
    return design


class _WithFeatures(nn.Module):
    """学生只返回 logits。导出时另取第一层卷积的原始响应供现场展示。"""
    def __init__(self, model):
        super().__init__()
        self.model = model
        first = next((m for m in model.modules() if isinstance(m, nn.Conv2d)), None)
        if first is None:
            raise ValueError("模型应包含 nn.Conv2d。")
        first.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        # 克隆，避免后续原地激活函数改写卷积输出。
        self.maps = output[:, :4].clone()

    def forward(self, image):
        scores = self.model(image)
        return scores, self.maps


@torch.no_grad()
def export(model, data: Samples) -> Path:
    """仅在三类样本的输出均通过对照检查后替换已有文件。"""
    student_id = check_student_id(data.student_id)
    target = ROOT / "submissions" / student_id / "model.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    current = ROOT / "submissions" / "current.txt"
    wrapped = _WithFeatures(deepcopy(model).cpu().eval()).eval()
    images, labels = data.val
    with TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / "model.onnx"
        torch.onnx.export(wrapped, images[:1], str(path), opset_version=17,
                          input_names=["image"], output_names=["logits", "features"])
        runtime = Predictor(path)
        for index in range(len(LABELS)):
            image = images[labels == index][:1]
            logits, maps = wrapped(image)
            rgb = np.rint(image[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            result = runtime.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.testing.assert_allclose(result.probs, logits.softmax(1)[0].numpy(), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(result.features, maps[0].numpy(), rtol=1e-4, atol=1e-5)
        design = _design(wrapped.model, images[:1], runtime.sha256)
        details = Path(temp) / "design.json"
        details.write_bytes(canonical(design) + b"\n")
        details.replace(target.with_name("design.json"))
        path.replace(target)
        if student_id != "demo" or not current.exists():
            marker = Path(temp) / "current.txt"
            marker.write_text(student_id + "\n", encoding="utf-8")
            marker.replace(current)
    print("三类样本的概率和卷积特征对照通过，已导出", target)
    print("模型设计和训练摘要保存在本机", target.with_name("design.json"))
    if student_id == "demo":
        print("演示导出不会覆盖已有的课程代号。交作业前请填好代号，用自己的手势照片重新训练。")
    return target
