"""教师准备一次固定测试集。在 FinalRPS 下运行 python -m arena.freeze。"""
from hashlib import sha256
from io import BytesIO

import cv2
import numpy as np

from .model import _samples, _read_image, center_square
from .protocol import ROOT, LABELS


def prepare():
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
    np.savez_compressed(buf, frames=np.stack(images), labels=np.array(labels, dtype=np.uint8),
                        normal_count=split)
    data = buf.getvalue()
    with dest.open("xb") as output:
        output.write(data)
    with pin.open("x", encoding="ascii") as output:
        output.write(sha256(data).hexdigest() + "\n")
    dest.chmod(0o444)
    pin.chmod(0o444)
    print(f"已生成 fixed.npz 和 fixed.sha256。普通 {split} 张，困难 {len(images)-split} 张。")
    print("将这两个文件放入学生的 FinalRPS 目录。教师保留原件，用于核对作业。")


if __name__ == "__main__":
    try:
        prepare()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
