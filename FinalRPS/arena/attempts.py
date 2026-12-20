"""教师端的单人正式测试账本。调用方在同一事务中读取、记分并持久化。"""
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import re
import secrets

from .protocol import UNLOCK_POINTS, check_hash, check_student_id

MAX_ATTEMPTS = 5


def _identity(student_id, login):
    student = check_student_id(student_id).upper()
    if student == "DEMO" or not isinstance(login, str) or not re.fullmatch(r"[a-zA-Z0-9-]{1,39}", login):
        raise ValueError("请使用正式课程代号和 GitHub 账号。")
    return student, login.lower()


def _code_hash(code):
    if not isinstance(code, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{24}", code):
        raise ValueError("一次码无效。")
    return sha256(code.encode("ascii")).hexdigest()


def issue(student_id, login):
    """只为首次登记的学生调用。明文一次码只传给教师，账本只保存摘要。"""
    student, account = _identity(student_id, login)
    codes = [secrets.token_urlsafe(18) for _ in range(MAX_ATTEMPTS)]
    return {"student_id": student, "login": account,
            "code_hashes": [_code_hash(code) for code in codes], "entries": []}, codes


def _slot(state, code_hash):
    check_hash(code_hash)
    for index, expected in enumerate(state["code_hashes"]):
        if secrets.compare_digest(expected, code_hash):
            return index
    raise ValueError("一次码无效。")


def authorize(state, student_id, login, code, request_id):
    return authorize_digest(state, student_id, login, _code_hash(code), request_id)


def authorize_digest(state, student_id, login, code_hash, request_id):
    """教师端核验凭证后检查资格，不扣次数。凭证摘要须保密。"""
    if _identity(student_id, login) != (state["student_id"], state["login"]):
        raise ValueError("账号与课程代号不匹配。")
    check_hash(request_id)
    slot = _slot(state, code_hash)
    for entry in state["entries"]:
        if entry["request_id"] == request_id:
            if entry["code_index"] != slot:
                raise ValueError("该请求已用其他一次码完成。")
            return entry
    if state.get("closed_utc"):
        raise ValueError("正式测试已结束，不能再次提交。")
    if len(state["entries"]) >= MAX_ATTEMPTS:
        raise ValueError(f"已完成 {MAX_ATTEMPTS} 次正式测试。")
    if any(entry["code_index"] == slot for entry in state["entries"]):
        raise ValueError("该一次码已使用。")
    return None


def _points(report):
    if report.get("hidden", {}).get("status") != "ok":
        raise ValueError("只有已完成的教师测试可以记分。")
    score = report["score"]
    for key, maximum in (("personal_points", 60), ("speed_points", 15), ("penalty", 5),
                         ("hidden_points", 25), ("total", 100)):
        value = score.get(key)
        if type(value) not in (int, float) or not 0 <= value <= maximum:
            raise ValueError("成绩超出范围。")
    personal = round(score["personal_points"] + score["speed_points"] - score["penalty"], 2)
    if personal < UNLOCK_POINTS or round(personal + score["hidden_points"], 2) != score["total"]:
        raise ValueError("个人成绩未达标或总分不一致。")
    return personal, score["hidden_points"], score["total"]


def record(state, student_id, login, code, request_id, report):
    return record_digest(state, student_id, login, _code_hash(code), request_id, report)


def record_digest(state, student_id, login, code_hash, request_id, report):
    """仅接收教师端已核实的报告。响应丢失后原请求可取回原成绩。"""
    previous = authorize_digest(state, student_id, login, code_hash, request_id)
    if previous is not None:
        return previous
    if check_student_id(report.get("student_id")).upper() != state["student_id"]:
        raise ValueError("报告与课程代号不匹配。")
    check_hash(report.get("model_sha256"))
    personal, hidden, total = _points(report)
    official = deepcopy(report)
    official["created_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    entry = {"attempt": len(state["entries"]) + 1, "created_utc": official["created_utc"],
             "request_id": request_id, "code_index": _slot(state, code_hash),
             "model_sha256": official["model_sha256"], "personal_points": personal,
             "hidden_points": hidden, "total": total, "report": official}
    state["entries"].append(entry)
    return entry


def best(state):
    """整次计最高总分，同分时保留最早的一次。"""
    return max(state["entries"], key=lambda entry: entry["total"], default=None)
