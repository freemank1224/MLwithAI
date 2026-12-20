"""在 FinalRPS/ 中运行 python arena/play_rps.py。"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "arena"

from .design import validate_design
from .integrity import verify_course
from .protocol import (ROOT, UNLOCK_POINTS, canonical, check_student_id, lock_reason,
                            make_report, read_json, verify_personal)


def _model_design(folder, predictor):
    try:
        design = read_json(folder / "design.json")
        validate_design(design, predictor.sha256)
        return design
    except (OSError, ValueError, RecursionError):
        print("未找到匹配的训练摘要，将从 ONNX 提取网络结构。重新运行 Notebook 导出可补全训练信息。")
        return predictor.design


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        draft = Path(temp) / path.name
        draft.write_bytes(data)
        draft.replace(path)


def _resume(path, student, predictor, design):
    if not path.is_file():
        raise ValueError("还没有个人成绩，请先完整运行 train.ipynb。")
    personal = read_json(path)
    verify_personal(personal, predictor.sha256)
    if personal["student_id"] != student or canonical(personal["design"]) != canonical(design):
        raise ValueError("课程代号或训练摘要与个人成绩不一致，请重新完成个人测试。")
    if personal["mode"] == "photos":
        # 用当前模型重放个人验证集。保留初测的实测用时，避免重测波动改变成绩。
        from .model import evaluate_photos
        actual = evaluate_photos(predictor)
        def outcomes(rows):
            return [(r["target"], r["prediction"]) for r in rows]
        if outcomes(actual) != outcomes(personal["rows"]):
            raise ValueError("个人验证照片或预测结果已变化，请重新完成个人测试。")
    return personal


def play(args):
    marker = ROOT / "submissions" / "current.txt"
    if not args.student and not marker.is_file():
        raise ValueError("请先运行 train.ipynb，或用 --student 指定课程代号。")
    student = check_student_id(args.student or marker.read_text(encoding="utf-8").strip())
    folder = ROOT / "submissions" / student
    if args.status or args.retry:
        from .submit import status, resend
        return status(student) if args.status else resend(student)
    from .model import Predictor, evaluate_photos
    predictor = Predictor(folder / "model.onnx")
    design = _model_design(folder, predictor)
    if not args.teacher:
        print(f"课程代号 {student}  |  模型 SHA-256 {predictor.sha256}")
    record = folder / "personal.json"
    if args.teacher:
        personal = _resume(record, student, predictor, design)
        verify_course(ROOT)
    else:
        mode = "photos" if args.photos else "live"
        if args.photos:
            rows = evaluate_photos(predictor)
        else:
            from .live import run_live
            rows = run_live(predictor, args.camera, duel=args.duel)
            if not rows:
                print("已退出，本次没有记录或上传。")
                return 0
        reason = lock_reason(student, design, mode, rows)
        if not reason:
            verify_course(ROOT)
        status = "locked" if reason else "pending"
        personal = make_report(student, predictor.sha256, rows, {"status": status}, mode=mode, design=design)
        _save(record, canonical(personal) + b"\n")
        print("个人成绩已保存在本机", record)
        if reason:
            print("教师测试尚未解锁。" + reason)
    if not args.teacher:
        s = personal["score"]
        print(f"个人阶段 {s['total']:.2f}/75（识别 {s['personal_points']}/60，速度 {s['speed_points']}/15，"
              f"超时扣 {s['penalty']}）。教师测试解锁线 {UNLOCK_POINTS}/75。")
    eligible = personal["hidden"]["status"] == "pending"
    if args.personal_only or args.offline or not eligible:
        if eligible:
            print("已达标。向老师领取一次码后，运行 teacher_test.ipynb。")
        print("本次只保存个人成绩，不计入正式次数。")
        return 0
    from .submit import run
    return run(predictor, personal)


def main(argv=None):
    parser = argparse.ArgumentParser(description="猜拳 CNN 作业")
    parser.add_argument("--student", help="默认使用 Notebook 最近导出的课程代号")
    parser.add_argument("--camera", type=int, default=0, help="摄像头序号，默认 0")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--photos", action="store_true", help="用 data/val 个人验证图片代替摄像头")
    group.add_argument("--duel", action="store_true", help="自由试玩，不留记录")
    group.add_argument("--teacher", action="store_true", help="核验已保存的个人成绩，再进行教师测试")
    group.add_argument("--retry", action="store_true", help="补传上次加密投递，不重新测评")
    group.add_argument("--status", action="store_true", help="用一次码查询个人正式次数和最高分")
    parser.add_argument("--offline", action="store_true", help="仅做个人练习")
    parser.add_argument("--personal-only", action="store_true", help="只在本机记录个人成绩，不加载教师测试集")
    args = parser.parse_args(argv)
    if args.personal_only and (args.teacher or args.retry or args.duel or args.status):
        parser.error("--personal-only 只能用于个人照片或摄像头测试。")
    if args.offline and (args.retry or args.teacher or args.status):
        parser.error("正式测试、查询和补传需要联网。")
    try:
        return play(args)
    except (OSError, ValueError, RuntimeError, ImportError, TypeError, KeyError, RecursionError, subprocess.SubprocessError) as exc:
        print(f"无法完成本次测试。{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
