"""CNN 作业的评分规则。提交和收作业时使用同一套公式。"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("rock", "paper", "scissors")
ROUNDS = 20
DEADLINE_MS = 150
VERSION = "rps-homework-3"
UNLOCK_POINTS = 60
MAX_BYTES = 256 * 1024


def check_student_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value):
        raise ValueError("代号应为 1–32 个英文字母、数字、下划线或连字符。")
    return value


def is_hit(row: dict) -> bool:
    return (row["prediction"] == row["target"] and row["stable"] and
            (row["stage"] != "speed" or row["latency_ms"] <= DEADLINE_MS))


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path: Path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f"记录 {path} 缺失、过大或为符号链接。")
    return json.loads(path.read_text(encoding="utf-8"))


def check_keys(value, keys: str) -> None:
    if type(value) is not dict or value.keys() != set(keys.split()):
        raise ValueError(f"字段必须且只能包含 {keys}")


def check_hash(value) -> None:
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("摘要必须是 64 位小写十六进制。")


def _validate_rows(mode: str, rows: list[dict]) -> None:
    if mode not in ("live", "photos") or type(rows) is not list or not 1 <= len(rows) <= 600:
        raise ValueError("模式或记录数量错误。")
    stages = ("normal", "speed") if mode == "live" else ("photos",)
    counts = {stage: Counter() for stage in stages}
    for row in rows:
        check_keys(row, "stage target prediction latency_ms confidence stable")
        stage = row["stage"]
        if stage not in stages or row["target"] not in LABELS or row["prediction"] not in LABELS:
            raise ValueError("关卡或类别错误。")
        if type(row["stable"]) is not bool or (not row["stable"] and (mode, stage) != ("live", "normal")):
            raise ValueError("稳定性标记错误。")
        t, p = row["latency_ms"], row["confidence"]
        if type(t) not in (int, float) or not 0 < t <= 60000:
            raise ValueError("耗时超出范围。")
        if type(p) not in (int, float) or not 0 <= p <= 1:
            raise ValueError("置信度超出范围。")
        counts[stage][row["target"]] += 1
    for count in counts.values():
        n = [count[label] for label in LABELS]
        if mode == "live" and (sum(n) != ROUNDS or max(n) - min(n) > 1):
            raise ValueError("现场两关各需 20 轮，类别均衡。")
        if mode == "photos" and min(n) == 0:
            raise ValueError("验证照片必须包含三类手势。")


def score(mode: str, rows: list[dict], hidden: dict | None = None) -> dict:
    _validate_rows(mode, rows)
    hits = sum(map(is_hit, rows))
    # 速度分取单帧推理时间。极速关另外考察限时命中率，避免把摄像头延迟重复计入。
    times = sorted(r["latency_ms"] for r in rows if r["stage"] != "speed")
    p95 = times[math.ceil(0.95 * len(times)) - 1]
    speed = max(0.0, min(1.0, math.log(DEADLINE_MS / max(0.5, p95)) / math.log(DEADLINE_MS / 0.5)))
    personal = round(60 * hits / len(rows), 2)
    fixed = 0.0
    if hidden and hidden["status"] == "ok":
        fixed = round(25 * hidden["correct"] / hidden["count"], 2)
    speed_points = round(15 * speed, 2)
    penalty = 5 if p95 > DEADLINE_MS else 0
    total = round(max(0, personal + fixed + speed_points - penalty), 2)
    return {"correct": hits, "count": len(rows), "personal_points": personal,
            "hidden_points": fixed, "p95_ms": round(p95, 4), "speed_points": speed_points,
            "penalty": penalty, "total": total}


def lock_reason(student_id, design, mode, rows):
    """本机和收作业端都按原始记录计算，不计入教师分，也不信任解锁标记。"""
    points = score(mode, rows)["total"]
    if student_id.lower() == "demo":
        return "演示模型不能参加教师测试。"
    if not design or not design["training"]:
        return "缺少匹配的训练记录，请用 train.ipynb 重新训练并导出。"
    if mode == "photos":
        counts = Counter(row["target"] for row in rows)
        if [counts[label] for label in LABELS] != design["training"]["val_counts"]:
            return "个人测试的各类照片数与训练时的验证集不符，请重新训练和测试。"
    if points < UNLOCK_POINTS:
        return f"个人阶段需要 {UNLOCK_POINTS}/75 分，还差 {UNLOCK_POINTS - points:.2f} 分。"
    return ""


def make_report(student_id: str, model_sha256: str, rows: list[dict],
                hidden: dict | None = None, *, mode: str = "live",
                design: dict | None = None) -> dict:
    hidden = {"status": "missing"} if hidden is None else hidden
    report = {"version": VERSION, "mode": mode, "student_id": student_id,
              "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
              "model_sha256": model_sha256, "rows": rows, "hidden": hidden,
              "design": design, "score": score(mode, rows, hidden)}
    validate(report)
    return report


def validate(report: dict) -> None:
    from .design import validate_design
    from .fixed import verify_fixed

    check_keys(report, "version mode student_id created_utc model_sha256 rows hidden score design")
    if report["version"] != VERSION:
        raise ValueError("作业版本不符。")
    check_student_id(report["student_id"])
    check_hash(report["model_sha256"])
    if report["design"] is not None:
        validate_design(report["design"], report["model_sha256"])
    if not isinstance(report["created_utc"], str):
        raise ValueError("时间格式无效。")
    datetime.strptime(report["created_utc"], "%Y-%m-%dT%H:%M:%S.%fZ")
    if isinstance(report["hidden"], dict) and report["hidden"].get("status") in ("pending", "ok"):
        reason = lock_reason(report["student_id"], report["design"], report["mode"], report["rows"])
        if reason:
            raise ValueError("教师测试尚未解锁。" + reason)
    verify_fixed(report["hidden"])
    if canonical(report["score"]) != canonical(score(report["mode"], report["rows"], report["hidden"])):
        raise ValueError("成绩与测试记录不符。")


def verify_personal(record, model_sha256):
    # 先限定本地记录状态，避免用户把正式报告当作个人记录，触发提前读取教师包。
    if type(record) is not dict or record.get("hidden") not in ({"status": "pending"}, {"status": "locked"}):
        raise ValueError("请先完成个人测试，不能使用最终报告代替个人成绩。")
    validate(record)
    if record["model_sha256"] != model_sha256:
        raise ValueError("模型已更换，请重新完成个人测试。")
    if record["hidden"]["status"] != "pending":
        reason = lock_reason(record["student_id"], record["design"], record["mode"], record["rows"])
        raise ValueError("教师测试尚未解锁。" + (reason or "请重新完成个人测试。"))
