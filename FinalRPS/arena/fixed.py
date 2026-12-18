"""作业测试只从课程指定的固定文件读取。训练和导出不调用本模块。"""
from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile

from .protocol import LABELS, ROOT, canonical, check_hash, check_keys

STATUS = {"missing": "没有固定测试文件", "invalid": "文件校验失败", "ok": "已完成"}


def load_fixed():
    import numpy as np

    path, pin = ROOT / "fixed.npz", ROOT / "fixed.sha256"
    if path.is_symlink() or pin.is_symlink():
        raise ValueError("固定测试文件不能使用符号链接。")
    expected = pin.read_text(encoding="ascii").strip()
    check_hash(expected)
    with path.open("rb") as stream:
        data = stream.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024 or sha256(data).hexdigest() != expected:
        raise ValueError("固定测试文件与老师指定的版本不符。")
    # 校验和解码使用相同字节，避免重新打开路径时文件已被替换。
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        frames, labels = archive["frames"], archive["labels"]
        split = int(archive["normal_count"].item())
    if (frames.dtype != np.uint8 or frames.shape != (labels.size, 64, 64, 3)
            or labels.ndim != 1 or labels.dtype != np.uint8
            or not 0 < split < labels.size <= 600 or np.any(labels >= len(LABELS))):
        raise ValueError("固定测试文件格式错误。")
    frames.flags.writeable = labels.flags.writeable = False
    return expected, frames, labels, split


def _summary(file_hash, labels, split, predictions):
    if (not isinstance(predictions, str) or len(predictions) != len(labels)
            or set(predictions) - set("012")):
        raise ValueError("固定测试预测不完整。")
    hits = [int(p) == int(y) for p, y in zip(predictions, labels)]
    return {"status": "ok", "sha256": file_hash, "predictions": predictions,
            "normal_correct": sum(hits[:split]), "normal_count": split,
            "hard_correct": sum(hits[split:]), "hard_count": len(labels) - split,
            "correct": sum(hits), "count": len(labels),
            "accuracy_pct": round(100 * sum(hits) / len(labels), 2)}


def evaluate_fixed(predictor):
    try:
        file_hash, frames, labels, split = load_fixed()
    except FileNotFoundError:
        return {"status": "missing"}
    except (ValueError, TypeError, OSError, BadZipFile, KeyError, EOFError):
        return {"status": "invalid"}
    predictions = "".join(str(LABELS.index(predictor.predict(frame).label)) for frame in frames)
    return _summary(file_hash, labels, split, predictions)


def verify_fixed(result):
    """收作业时用教师自己的文件对照预测序列，无需接收学生模型或照片。"""
    if type(result) is not dict or not isinstance(result.get("status"), str) or result["status"] not in STATUS:
        raise ValueError("缺少固定测试状态。")
    if result["status"] != "ok":
        check_keys(result, "status")
        return
    file_hash, _, labels, split = load_fixed()
    expected = _summary(file_hash, labels, split, result.get("predictions"))
    if canonical(expected) != canonical(result):
        raise ValueError("固定测试记录与课程指定文件不一致。")
