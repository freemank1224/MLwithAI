"""本机手势采集。只有主动按键才会把中央方形画面写入 data/。"""
import argparse
from pathlib import Path
import sys
import time
from uuid import uuid4

import cv2

if __package__:
    from .model import LABELS, ROOT, center_square
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from arena.model import LABELS, ROOT, center_square


def capture(split: str, camera: int):
    window = "RPS | " + split
    target = ROOT / "data" / split
    cam = cv2.VideoCapture(camera)
    try:
        if not cam.isOpened():
            raise RuntimeError("无法打开摄像头，请检查相机权限、关闭占用相机的程序，或指定 --camera 1。")
        label = LABELS[0]
        saved = dict.fromkeys(LABELS, 0)
        remaining = 0
        due = 0.0
        print(f"保存到 {target}。1 石头、2 布、3 剪刀，空格单拍，B 连拍 10 张，Q 退出。")
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                raise RuntimeError("读不到摄像头画面，请检查连接。")
            image = center_square(frame)
            preview = cv2.resize(image, (540, 540))
            preview = cv2.copyMakeBorder(preview, 48, 60, 0, 0, cv2.BORDER_CONSTANT)
            captions = [
                (31, f"{split} / {label}   +{saved[label]} this session   burst: {remaining}"),
                (610, "1 Rock      2 Paper      3 Scissors"),
                (635, "Space: save     B: burst     Q: quit"),
            ]
            for y, text in captions:
                cv2.putText(preview, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.60, (230, 245, 250), 1, cv2.LINE_AA)
            cv2.imshow(window, preview)
            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in b"123":
                label = LABELS[key - ord("1")]
                remaining = 0
            elif key in b" bB":
                remaining = 1 if key == ord(" ") else 10
                due = 0.0
            if remaining and time.monotonic() >= due:
                folder = target / label
                folder.mkdir(parents=True, exist_ok=True)
                # 用原始裁剪图，不镜像、不叠字，路径可包含中文。
                success, data = cv2.imencode(".jpg", image)
                if not success:
                    raise RuntimeError("照片编码失败。")
                data.tofile(folder / f"{uuid4().hex}.jpg")
                saved[label] += 1
                remaining -= 1
                due = time.monotonic() + 0.30
        print("本次新增", saved)
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True, help="训练集或验证集")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    args = parser.parse_args()
    try:
        capture(args.split, args.camera)
    except (OSError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"采集失败。{exc}\n")
