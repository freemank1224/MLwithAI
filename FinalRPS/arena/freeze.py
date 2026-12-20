"""教师准备固定测试集。可加 --webp 压缩发布包中的图片。"""
import argparse
from hashlib import sha256
from io import BytesIO

import cv2
import numpy as np

from .model import _samples, _read_image, center_square
from .protocol import ROOT, LABELS


def _encode_webp(images):
    encoded = []
    for frame in images:
        ok, data = cv2.imencode(".webp", frame, [cv2.IMWRITE_WEBP_QUALITY, 90])
        if not ok:
            raise ValueError("无法压缩 WebP 图片，请检查课程 OpenCV 环境。")
        encoded.append(data)
    # 不同图片长度不同。只保存字节和各张长度，读取时不需要 pickle。
    return {"webp": np.concatenate(encoded),
            "lengths": np.array([data.size for data in encoded], dtype=np.int32)}


def prepare(*, webp=False):
    dest = ROOT / "fixed.npz"
    pin = ROOT / "fixed.sha256"
    if dest.exists() or pin.exists() or dest.is_symlink() or pin.is_symlink():
        raise ValueError("已有固定测试集。需要换题时请先由教师移走 fixed.npz 和 fixed.sha256。")
    images, labels = [], []
    for stage in ("normal", "hard"):
        for digest, label, path in _samples(ROOT / "hidden", stage):
            frame = _read_image(stage, label, digest, path)
            images.append(cv2.resize(center_square(frame), (64, 64), interpolation=cv2.INTER_AREA))
            labels.append(LABELS.index(label))
        if stage == "normal":
            split = len(images)
    buf = BytesIO()
    payload = _encode_webp(images) if webp else {"frames": np.stack(images)}
    np.savez_compressed(buf, **payload, labels=np.array(labels, dtype=np.uint8), normal_count=split)
    data = buf.getvalue()
    with dest.open("xb") as output:
        output.write(data)
    with pin.open("x", encoding="ascii") as output:
        output.write(sha256(data).hexdigest() + "\n")
    dest.chmod(0o444)
    pin.chmod(0o444)
    print(f"已生成 fixed.npz 和 fixed.sha256。普通 {split} 张，困难 {len(images)-split} 张。")
    print(f"fixed.npz 大小 {len(data) / 1024:.1f} KiB，{'WebP 有损压缩，质量 90' if webp else '保留缩放后的像素'}。")
    print("教师保留 fixed.npz 用于核对作业。请运行 python -m arena.seal 生成学生用的加密包。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webp", action="store_true", help="用 WebP 有损压缩 64×64 测试图片，质量 90")
    args = parser.parse_args()
    try:
        prepare(webp=args.webp)
    except (OSError, ValueError, cv2.error) as error:
        raise SystemExit(str(error))
