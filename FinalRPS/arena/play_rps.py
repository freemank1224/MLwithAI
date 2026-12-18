"""在 FinalRPS/ 中运行 python arena/play_rps.py。"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena.protocol import ROOT, canonical, check_student_id, digest, make_report, read_json
from arena.upload import UPSTREAM, upload_report


def play(args):
    from arena.model import Predictor, evaluate_photos
    from arena.fixed import STATUS, evaluate_fixed

    marker = ROOT / "submissions" / "current.txt"
    if not args.student and not marker.is_file():
        raise ValueError("请运行 train.ipynb 最后一格，或用 --student 指定课程代号。")
    student = check_student_id(args.student or marker.read_text(encoding="utf-8").strip())
    predictor = Predictor(ROOT / "submissions" / student / "model.onnx")
    print(f"课程代号 {student}  |  模型 SHA-256 {predictor.sha256}")
    upload = not (args.offline or args.duel or student.lower() == "demo")
    if upload:
        print(f"完成后将向 {UPSTREAM} 公开提交作业 PR，含代号、模型摘要、时间、成绩和逐轮记录。"
              "程序会自动创建或使用个人 Fork。请使用课程代号。仅本机测试请使用 --offline。")
    if args.photos:
        rows = evaluate_photos(predictor)
    else:
        from arena.live import run_live
        rows = run_live(predictor, args.camera, duel=args.duel)
        if not rows:
            print("已退出，本次没有记录或上传。")
            return 0
    hidden = evaluate_fixed(predictor)
    report = make_report(student, predictor.sha256, rows, hidden, mode="photos" if args.photos else "live")
    path = ROOT / "outbox" / f"{digest(report)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(report) + b"\n")
    scores = report["score"]
    if hidden["status"] == "ok":
        print(f"固定测试 {hidden['correct']}/{hidden['count']} 张正确，准确率 {hidden['accuracy_pct']}%")
    else:
        print(f"{STATUS[hidden['status']]}。固定测试计 0 分，仍可交作业。")
    print(f"个人 {scores['personal_points']}/60  |  固定 {scores['hidden_points']}/25  |  "
          f"速度 {scores['speed_points']}/15  |  超时扣分 {scores['penalty']}  |  总分 {scores['total']}/100")
    print("本机记录", path)
    if not upload:
        print("本次仅本地保存，不上传。")
        return 0
    return send(path)


def send(path):
    try:
        url = upload_report(read_json(path))
    except (OSError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"未确认上传成功。{exc}\n补传命令  python arena/play_rps.py --retry \"{path}\"",
              file=sys.stderr)
        return 2
    print("已投递。查看自动收录状态", url)
    return 0


def main():
    parser = argparse.ArgumentParser(description="猜拳 CNN 作业")
    parser.add_argument("--student", help="默认使用 Notebook 最近导出的课程代号")
    parser.add_argument("--camera", type=int, default=0, help="摄像头序号，默认 0")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--photos", action="store_true", help="用 data/val 个人验证图片代替摄像头")
    group.add_argument("--duel", action="store_true", help="自由试玩，不留记录")
    group.add_argument("--retry", type=Path, help="补传一份作业记录 JSON")
    parser.add_argument("--offline", action="store_true", help="仅在本机保存记录")
    args = parser.parse_args()
    if args.retry and args.offline:
        parser.error("--retry 和 --offline 不能同时使用。")
    try:
        return send(args.retry) if args.retry else play(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"无法完成本次测试。{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
