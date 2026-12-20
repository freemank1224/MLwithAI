"""作业测试只从课程指定的固定文件读取。训练和导出不调用本模块。"""
from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile

from .integrity import verify_course
from .protocol import LABELS, ROOT, canonical, check_hash, check_keys, verify_personal
from .seal import HEADER, MAX_PLAIN, counts, decrypt

STATUS = {"missing": "没有固定测试文件", "invalid": "文件校验失败", "ok": "已完成",
          "locked": "教师测试未解锁", "pending": "已达标，待教师测试"}

# 只在当前进程记住核分所需的标签，避免生成、复核和投递同一份报告时反复询问密码。
# 每次实际推理仍然需要密码。既不缓存密码，也不向磁盘写解密文件。
_verified_labels = None


def _decode_webp(data, lengths):
    import cv2
    import numpy as np

    frames = []
    for part in np.split(data, lengths.cumsum()[:-1]):
        try:
            frame = cv2.imdecode(part, cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise ValueError("固定测试集的 WebP 图片无法解码。") from exc
        if frame is None or frame.shape != (64, 64, 3):
            raise ValueError("固定测试集的 WebP 图片无效。")
        frames.append(frame)
    return np.stack(frames)


def load_fixed(*, decode=True, password=None):
    """读取测试包。仅核验公开报告时无标签，最后一项返回两组张数。"""
    global _verified_labels

    path, pin, package = ROOT / "fixed.npz", ROOT / "fixed.sha256", ROOT / "fixed.enc"
    if path.is_symlink() or pin.is_symlink() or package.is_symlink():
        raise ValueError("固定测试文件不能使用符号链接。")
    expected = pin.read_text(encoding="ascii").strip()
    check_hash(expected)
    sealed = package.is_file() and (decode or not path.exists())
    if sealed and not decode:
        with package.open("rb") as stream:
            sizes = counts(stream.read(HEADER.size))
        if _verified_labels and _verified_labels[0] == expected:
            _, _, labels, split = _verified_labels
            if sizes != (split, len(labels) - split):
                raise ValueError("测试包头与实际分组不符。")
            return _verified_labels
        return expected, None, None, sizes

    import numpy as np
    if sealed:
        with package.open("rb") as stream:
            ciphertext = stream.read(12 * 1024 * 1024 + 1)
        if len(ciphertext) > 12 * 1024 * 1024:
            raise ValueError("加密测试包过大。")
        data = decrypt(ciphertext, password)
    else:
        with path.open("rb") as stream:
            data = stream.read(MAX_PLAIN + 1)
    if len(data) > MAX_PLAIN or sha256(data).hexdigest() != expected:
        raise ValueError("固定测试文件与老师指定的版本不符。")
    # 校验和解码使用相同字节，避免重新打开路径时文件已被替换。
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        labels = archive["labels"]
        split = int(archive["normal_count"].item())
        if (labels.ndim != 1 or labels.dtype != np.uint8
                or not 0 < split < labels.size <= 600 or np.any(labels >= len(LABELS))):
            raise ValueError("固定测试文件格式错误。")
        if "webp" in archive:
            encoded, lengths = archive["webp"], archive["lengths"]
            if (encoded.dtype != np.uint8 or encoded.ndim != 1 or lengths.dtype != np.int32
                    or lengths.shape != labels.shape or np.any(lengths <= 0)
                    or lengths.sum(dtype=np.int64) != encoded.size):
                raise ValueError("固定测试集的 WebP 图片长度错误。")
            frames = _decode_webp(encoded, lengths) if decode else None
        else:
            frames = archive["frames"]
            if frames.dtype != np.uint8 or frames.shape != (labels.size, 64, 64, 3):
                raise ValueError("固定测试文件格式错误。")
    if frames is not None:
        frames.flags.writeable = False
    labels.flags.writeable = False
    if sealed:
        if counts(ciphertext[:HEADER.size]) != (split, len(labels) - split):
            raise ValueError("测试包头与实际分组不符。")
        _verified_labels = (expected, None, labels, split)
    return expected, frames, labels, split


def _tally(file_hash, predictions, normal, hard, n_correct, h_correct):
    if (not isinstance(predictions, str) or len(predictions) != normal + hard
            or set(predictions) - set("012")):
        raise ValueError("固定测试预测不完整。")
    for hits, size in ((n_correct, normal), (h_correct, hard)):
        if type(hits) is not int or not 0 <= hits <= size:
            raise ValueError("固定测试正确数超出范围。")
    total = n_correct + h_correct
    return {"status": "ok", "sha256": file_hash, "predictions": predictions,
            "normal_correct": n_correct, "normal_count": normal,
            "hard_correct": h_correct, "hard_count": hard,
            "correct": total, "count": normal + hard,
            "accuracy_pct": round(100 * total / (normal + hard), 2)}


def _summary(file_hash, labels, split, predictions):
    if not isinstance(predictions, str):
        raise ValueError("缺少固定测试预测。")
    hits = [p == str(int(y)) for p, y in zip(predictions, labels)]
    return _tally(file_hash, predictions, split, len(labels) - split, sum(hits[:split]), sum(hits[split:]))


def evaluate_fixed(predictor, personal, *, password=None):
    verify_personal(personal, predictor.sha256)
    verify_course(ROOT)
    try:
        file_hash, frames, labels, split = load_fixed(password=password)
    except FileNotFoundError:
        return {"status": "missing"}
    except (ValueError, TypeError, OSError, BadZipFile, KeyError, EOFError):
        return {"status": "invalid"}
    predictions = "".join(str(LABELS.index(predictor.predict(frame).label)) for frame in frames)
    return _summary(file_hash, labels, split, predictions)


def verify_fixed(result):
    """持有标签时逐张核对。公开仓库仅核对版本、分组数量、命中统计与计分。"""
    if type(result) is not dict or not isinstance(result.get("status"), str) or result["status"] not in STATUS:
        raise ValueError("缺少固定测试状态。")
    if result["status"] != "ok":
        check_keys(result, "status")
        return
    file_hash, _, labels, split = load_fixed(decode=False)
    if labels is None:
        expected = _tally(file_hash, result.get("predictions"), *split,
                          result.get("normal_correct"), result.get("hard_correct"))
    else:
        expected = _summary(file_hash, labels, split, result.get("predictions"))
    if canonical(expected) != canonical(result):
        raise ValueError("固定测试记录与课程指定文件不一致。")
