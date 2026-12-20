"""在 FinalRPS/ 中运行 python arena/play_rps.py。"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena.design import validate_design
from arena.integrity import verify_course
from arena.protocol import (ROOT, UNLOCK_POINTS, canonical, check_student_id, lock_reason,
                            make_report, read_json, verify_personal)
from arena.report import filename, read_report, render_report
from arena.upload import UPSTREAM, upload_report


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
        from arena.model import evaluate_photos
        actual = evaluate_photos(predictor)
        def outcomes(rows):
            return [(r["target"], r["prediction"]) for r in rows]
        if outcomes(actual) != outcomes(personal["rows"]):
            raise ValueError("个人验证照片或预测结果已变化，请重新完成个人测试。")
    return personal


def play(args):
    from arena.model import Predictor, evaluate_photos
    from arena.fixed import STATUS, evaluate_fixed

    marker = ROOT / "submissions" / "current.txt"
    if not args.student and not marker.is_file():
        raise ValueError("请先运行 train.ipynb，或用 --student 指定课程代号。")
    student = check_student_id(args.student or marker.read_text(encoding="utf-8").strip())
    folder = ROOT / "submissions" / student
    predictor = Predictor(folder / "model.onnx")
    design = _model_design(folder, predictor)
    print(f"课程代号 {student}  |  模型 SHA-256 {predictor.sha256}")
    upload = not (args.offline or args.personal_only or args.duel or student.lower() == "demo")
    if upload:
        print(f"完成后将向 {UPSTREAM} 公开提交一份设计报告，含代号、网络结构、训练统计、成绩和逐轮记录。"
              "程序会自动创建或使用个人 Fork。请使用课程代号。仅本机测试请使用 --offline。")
    record = folder / "personal.json"
    if args.teacher:
        personal = _resume(record, student, predictor, design)
        rows, mode = personal["rows"], personal["mode"]
    else:
        mode = "photos" if args.photos else "live"
        if args.photos:
            rows = evaluate_photos(predictor)
        else:
            from arena.live import run_live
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
            print("教师测试尚未解锁。"+ reason)
    s = personal["score"]
    print(f"个人阶段 {s['total']:.2f}/75（识别 {s['personal_points']}/60，速度 {s['speed_points']}/15，"
          f"超时扣 {s['penalty']}）。教师测试解锁线 {UNLOCK_POINTS}/75。")
    eligible = personal["hidden"]["status"] == "pending"
    if args.personal_only:
        if eligible:
            print("已达标。请向老师领取测试密码，打开 teacher_test.ipynb 运行全部单元格。")
        print("本次只保存个人成绩，未读取教师测试集，未上传。")
        return 0
    hidden = evaluate_fixed(predictor, personal) if eligible else {"status": "locked"}
    if args.teacher and hidden["status"] != "ok":
        raise ValueError(STATUS[hidden["status"]] + "。请同步课程仓库后重试，个人成绩已保留。")
    report = make_report(student, predictor.sha256, rows, hidden, mode=mode, design=design)
    path = ROOT / "outbox" / filename(student)
    _save(path, render_report(report))
    scores = report["score"]
    if hidden["status"] == "ok":
        print(f"固定测试 {hidden['correct']}/{hidden['count']} 张正确，准确率 {hidden['accuracy_pct']}%")
    else:
        print(f"{STATUS[hidden['status']]}。固定测试计 0 分，仍可交作业。")
    print(f"个人 {scores['personal_points']}/60  |  固定 {scores['hidden_points']}/25  |  "
          f"速度 {scores['speed_points']}/15  |  超时扣分 {scores['penalty']}  |  总分 {scores['total']}/100")
    print("本机设计报告", path)
    if not upload:
        print("本次仅本地保存，不上传。")
        return 0
    return send(path)


def send(path):
    try:
        url = upload_report(read_report(path))
    except (OSError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"未确认上传成功。{exc}\n补传命令  python arena/play_rps.py --retry \"{path}\"",
              file=sys.stderr)
        return 2
    print("已投递。查看自动收录状态", url)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="猜拳 CNN 作业")
    parser.add_argument("--student", help="默认使用 Notebook 最近导出的课程代号")
    parser.add_argument("--camera", type=int, default=0, help="摄像头序号，默认 0")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--photos", action="store_true", help="用 data/val 个人验证图片代替摄像头")
    group.add_argument("--duel", action="store_true", help="自由试玩，不留记录")
    group.add_argument("--teacher", action="store_true", help="核验已保存的个人成绩，再进行教师测试")
    group.add_argument("--retry", type=Path, help="补传一份 Markdown 设计报告")
    parser.add_argument("--offline", action="store_true", help="仅在本机保存报告")
    parser.add_argument("--personal-only", action="store_true", help="只在本机记录个人成绩，不加载教师测试集")
    args = parser.parse_args(argv)
    if args.personal_only and (args.teacher or args.retry or args.duel):
        parser.error("--personal-only 只能用于个人照片或摄像头测试。")
    if args.retry and args.offline:
        parser.error("--retry 和 --offline 不能同时使用。")
    try:
        return send(args.retry) if args.retry else play(args)
    except (OSError, ValueError, RuntimeError, ImportError, TypeError, RecursionError) as exc:
        print(f"无法完成本次测试。{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
