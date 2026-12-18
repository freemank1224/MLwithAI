"""摄像头测试与自由试玩。全程只在内存中处理画面。"""
from random import shuffle
from time import perf_counter

import cv2
import numpy as np

from .model import LABELS, center_square
from .protocol import DEADLINE_MS, ROUNDS, is_hit

_WINDOW = "RPS / Vision Arena"
_COUNTER = {"rock": "paper", "paper": "scissors", "scissors": "rock"}
_STAGES = {"normal": 2.0, "speed": 1.2}  # 出拳准备时间，秒
_TOTAL = len(_STAGES) * ROUNDS

# OpenCV 用 BGR。HUD 使用 ASCII，避免各平台缺少中文字体。
_INK, _PANEL, _LINE = (34, 25, 20), (51, 38, 29), (79, 63, 52)
_WHITE, _DIM = (250, 245, 238), (194, 179, 165)
_MINT, _GOLD, _RED = (186, 237, 93), (90, 205, 255), (112, 117, 255)


def _targets():
    """每组随机排列三种手势，避免相邻两轮出相同手势。"""
    targets = []
    while len(targets) < ROUNDS:
        group = list(LABELS)
        shuffle(group)
        if targets and targets[-1] == group[0]:
            group.reverse()
        targets.extend(group)
    return targets[:ROUNDS]


def _record(stage, target, samples, read_predict_ms):
    last = samples[-1]
    return {
        "stage": stage,
        "target": target,
        "prediction": last.label,
        "latency_ms": float(read_predict_ms if stage == "speed" else last.elapsed_ms),
        "confidence": float(max(last.probs)),
        "stable": all(p.label == last.label for p in samples),
    }


def _verdict(row):
    if is_hit(row):
        return "HIT  +1", _MINT
    if not row["stable"]:
        return "UNSTABLE", _RED
    if row["stage"] == "speed" and row["latency_ms"] > DEADLINE_MS:
        return "TOO SLOW", _RED
    return "MISS", _RED


def _hand(image, label, color):
    """在 80 x 80 小图上画出拳、掌或 V 形手势。"""
    def stroke(a, b, width=10, fill=color):
        cv2.line(image, a, b, fill, width, cv2.LINE_AA)

    cv2.rectangle(image, (18, 38), (68, 68), color, -1)
    stroke((28, 66), (58, 66), 19)
    for i, top in enumerate((14, 8, 11, 22)):
        x = 22 + 14 * i
        if label == "paper":
            stroke((x, 42), (x, top))
        elif label == "scissors" and i < 2:
            stroke((x + 6, 42), (10 + i * 40, 9))
        else:
            stroke((x, 41), (x, 29))
            stroke((x + 7, 29), (x + 7, 41), 2, _PANEL)
    if label == "paper":
        stroke((23, 60), (7, 39), 12)
    else:
        stroke((17, 48), (45, 48), 15, _PANEL)
        stroke((17, 48), (45, 48), 10)


def _dashboard(frame, pred, stage, target="", index=0, hits=0, status="", accent=_MINT):
    ui = np.full((652, 1024, 3), _INK, dtype=np.uint8)

    def text(x, y, value, scale=0.55, color=_WHITE, weight=1):
        cv2.putText(ui, value, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, weight, cv2.LINE_AA)

    text(24, 44, "RPS / VISION ARENA", 0.84, _WHITE, 2)
    text(564, 44, stage.upper(), 0.68, accent)
    cv2.line(ui, (24, 64), (1000, 64), _LINE, 4)
    if target:
        text(702, 44, f"{index % ROUNDS + 1:02} / {ROUNDS}", 0.65)
        text(842, 44, f"HITS  {hits:02} / {_TOTAL}", 0.63, _MINT)
        cv2.line(ui, (24, 64), (24 + (index + 1) * 976 // _TOTAL, 64), accent, 4)

    ui[84:596, 24:536] = cv2.resize(center_square(frame), (512, 512))
    cv2.rectangle(ui, (22, 82), (537, 597), accent, 2)
    for y in (84, 202):
        cv2.rectangle(ui, (564, y), (1000, y + 104), _PANEL, -1)
    if target:
        text(582, 115, "SHOW", 0.52, _DIM)
        text(674, 115, status, 0.54, accent)
        text(582, 166, target.upper(), 1.2, accent, 2)
        _hand(ui[96:176, 902:982], target, accent)
    else:
        text(582, 118, "CENTER YOUR HAND", 0.55, _DIM)
        text(582, 164, "ANY GESTURE" if stage == "duel" else "SPACE TO START", 1, _MINT, 2)
    counter = _COUNTER[pred.label]
    text(582, 233, "AI COUNTER", 0.52, _DIM)
    text(582, 284, counter.upper(), 1.2, _GOLD, 2)
    _hand(ui[214:294, 902:982], counter, _GOLD)

    text(564, 344, "CONFIDENCE", 0.53, _DIM)
    text(804, 344, f"MODEL   {pred.elapsed_ms:.1f} ms", 0.53, _DIM)
    for i, (label, prob) in enumerate(zip(LABELS, pred.probs)):
        y = 379 + i * 36
        color = _MINT if label == pred.label else _DIM
        text(564, y, label.upper(), 0.56, color)
        cv2.rectangle(ui, (678, y - 12), (920, y - 3), _LINE, -1)
        width = round(242 * float(prob))
        if width:
            cv2.rectangle(ui, (678, y - 12), (678 + width, y - 3), color, -1)
        text(942, y, f"{prob:3.0%}", 0.56, color)

    text(564, 490, "CONV FEATURE MAPS", 0.53, _DIM)
    for i, feature in enumerate(pred.features[:4]):
        # 各通道独立拉伸亮度，仅供展示。常量通道显示为单色。
        values = cv2.normalize(feature, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        tile = cv2.resize(values, (92, 92), interpolation=cv2.INTER_NEAREST)
        x = 564 + 114 * i
        ui[504:596, x:x + 92] = cv2.applyColorMap(tile, cv2.COLORMAP_VIRIDIS)

    tips = {
        "preview": "Follow the SHOW prompts. The AI counters its own prediction.",
        "duel": "Free play   /   No scores saved",
        "normal": "Hold your gesture for 3 matching predictions after GO.",
        "speed": f"First frame after GO   /   Camera + model within {DEADLINE_MS} ms",
    }
    text(24, 631, tips[stage], 0.55, _DIM)
    text(855, 631, "Q / ESC   Exit", 0.55)
    return ui


class _Cancelled(Exception):
    pass


def _show(image, delay=1):
    cv2.imshow(_WINDOW, image)
    key = cv2.waitKey(delay) & 0xFF
    if key in (27, ord("q"), ord("Q")):
        raise _Cancelled
    try:
        visible = cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        # 有些后端在关闭窗口后会直接报告句柄不存在。
        raise _Cancelled from None
    if visible < 1:
        raise _Cancelled
    return key


def _read(camera, predictor):
    ok, frame = camera.read()
    if not ok or frame is None:
        raise RuntimeError("读不到摄像头画面，请检查连接后重新开始。")
    return frame, predictor.predict(frame)


def run_live(predictor, camera: int = 0, *, duel: bool = False) -> list[dict]:
    """返回完整的两关逐轮记录。自由试玩或中途退出均返回空列表。"""
    stream = cv2.VideoCapture(camera)
    records = []
    hits = 0
    opened = False
    try:
        if not stream.isOpened():
            raise RuntimeError("无法打开摄像头，请检查相机权限、关闭占用相机的程序，或指定 --camera 1。")
        cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
        opened = True
        cv2.resizeWindow(_WINDOW, 1024, 652)
        print("请把手放在画面中央。ROCK 石头，PAPER 布，SCISSORS 剪刀。Q 或 Esc 退出。")
        if duel:
            print("自由试玩，随时出拳，观察 AI 反制与卷积特征，不计分。")
        else:
            print(f"空格开始，按 SHOW 提示出拳。常规关需连续 3 帧稳定，极速关限时 {DEADLINE_MS} 毫秒。")
        while True:
            frame, pred = _read(stream, predictor)
            key = _show(_dashboard(frame, pred, "duel" if duel else "preview"))
            if not duel and key == ord(" "):
                break

        for stage, prepare in _STAGES.items():
            for target in _targets():
                index = len(records)
                deadline = perf_counter() + prepare
                while True:
                    frame, pred = _read(stream, predictor)
                    remaining = deadline - perf_counter()
                    prompt = f"IN {remaining:.1f} s" if remaining > 0 else "GO"
                    _show(_dashboard(frame, pred, stage, target, index, hits, prompt))
                    if remaining <= 0:
                        break

                # GO 展示后重新采样，计时包括取帧、预处理和推理，不包含 UI 绘制。
                samples = []
                start = perf_counter()
                for _ in range(3 if stage == "normal" else 1):
                    frame, pred = _read(stream, predictor)
                    samples.append(pred)
                row = _record(stage, target, samples, (perf_counter() - start) * 1000)
                records.append(row)
                hits += int(is_hit(row))
                status, accent = _verdict(row)
                if stage == "speed":
                    status += f"   {row['latency_ms']:.1f} ms"
                _show(_dashboard(frame, pred, stage, target, index, hits, status, accent), 650)
        return records
    except _Cancelled:
        return []
    except cv2.error as exc:
        raise RuntimeError("摄像头窗口不可用。请在有桌面的环境中检查 OpenCV 和相机权限。") from exc
    finally:
        stream.release()
        if opened:
            # 用户点击窗口关闭时，部分后端已销毁窗口。
            try:
                cv2.destroyWindow(_WINDOW)
            except cv2.error:
                pass
