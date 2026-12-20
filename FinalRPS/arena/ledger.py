"""教师密文记录、每个一次码可读的个人回执和加密报告。"""
from base64 import urlsafe_b64encode
from datetime import datetime, timezone
from hashlib import sha256
import json

from cryptography.fernet import Fernet, InvalidToken

from . import attempts
from .protocol import ROOT, canonical, check_hash, check_student_id, validate
from .report import render_report


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _version():
    version = (ROOT / "fixed.sha256").read_text(encoding="ascii").strip()
    check_hash(version)
    return version


def _cipher(material):
    return Fernet(urlsafe_b64encode(sha256(material).digest()))


def _seal(cipher, obj):
    return cipher.encrypt(canonical(obj)).decode("ascii")


def _open(cipher, text):
    try:
        return json.loads(cipher.decrypt(text.encode("ascii")))
    except (InvalidToken, UnicodeError, AttributeError, RecursionError) as exc:
        raise ValueError("无法核验加密记录。") from exc


def _tag(proof):
    return sha256(b"slot:" + bytes.fromhex(proof)).hexdigest()


def _receipt(proof):
    return _cipher(b"view:" + bytes.fromhex(proof))


def enroll(student_id, login, password, key):
    """只在教师本机生成。收取端持有每个码的摘要，不能由此打开测试包。"""
    state, codes = attempts.issue(student_id, login)
    state.update(issued_utc=_now(), version=_version(), unlock=[])
    for code in codes:
        # 测试包密码只用原始高熵随机码封装，不使用交作业用的摘要。
        state["unlock"].append(_seal(_cipher(b"test:" + code.encode("ascii")),
                                     {"password": password, "version": state["version"]}))
    return _pack(state, key), codes


def _pack(state, key):
    winner = attempts.best(state)
    summary = {"student_id": state["student_id"], "login": state["login"], "version": state["version"],
               "count": len(state["entries"]), "best": winner["total"] if winner else None,
               "closed": bool(state.get("closed_utc"))}
    slots = {}
    for i, proof in enumerate(state["code_hashes"]):
        used = next((e["request_id"] for e in state["entries"] if e["code_index"] == i), None)
        receipt = dict(summary, used=used, unlock=None if used or summary["closed"] else state["unlock"][i])
        slots[_tag(proof)] = _seal(_receipt(proof), receipt)
    return canonical({"teacher": _seal(Fernet(key), state), "slots": slots}) + b"\n"


def unpack(raw, key, student_id):
    state = _open(Fernet(key), json.loads(raw)["teacher"])
    if state["student_id"] != check_student_id(student_id).upper() or state["version"] != _version():
        raise ValueError("记录的代号或测试包版本不符。")
    return state


def view(raw, student_id, login, proof):
    """只返回本账号的累计次数、最高分和本次凭证的使用状态。"""
    check_hash(proof)
    value = json.loads(raw)["slots"].get(_tag(proof))
    if value is None:
        raise ValueError("一次码无效，请核对老师发给你的码。")
    result = _open(_receipt(proof), value)
    if (result["student_id"] != student_id.upper() or result["login"] != login.lower()
            or result["version"] != _version()):
        raise ValueError("GitHub 账号、课程代号或测试包版本不符。")
    return result


def test_password(status, code):
    if status["closed"] or status["count"] >= attempts.MAX_ATTEMPTS:
        raise ValueError("正式测试已结束。")
    if status["used"]:
        raise ValueError("该一次码已使用。")
    data = _open(_cipher(b"test:" + code.encode("ascii")), status["unlock"])
    if data["version"] != _version() or not data["password"]:
        raise ValueError("一次码与测试集不匹配。")
    return data["password"]


def packet(report, proof):
    """只加密统一报告。外层标识用于定位收取端的验码凭证。"""
    from .upload import check_packet
    render_report(report)
    body = _seal(Fernet(urlsafe_b64encode(bytes.fromhex(proof))), report)
    data = f"RPS4.{_tag(proof)}.{body}\n".encode("ascii")
    check_packet(data)
    return data


def accept(raw, key, student_id, login, data):
    """在 GitHub 受信任的工作流中核对账号、扣次并写入官方时间。"""
    from .upload import check_packet
    check_packet(data)
    state = unpack(raw, key, student_id)
    _, tag, payload = data.decode("ascii").strip().split(".")
    proof = next((p for p in state["code_hashes"] if _tag(p) == tag), None)
    if not proof:
        raise ValueError("一次码无效。")
    args = (state, student_id, login, proof, sha256(data).hexdigest())
    if attempts.authorize_digest(*args) is not None:
        return None, state
    report = _open(Fernet(urlsafe_b64encode(bytes.fromhex(proof))), payload)
    # 严格检查正式报告、原始行、门槛、版本、统计、总分与大小，拒绝附带任意字段。
    render_report(report)
    entry = attempts.record_digest(*args, report)
    validate(entry["report"])
    if len(state["entries"]) == attempts.MAX_ATTEMPTS:
        state["closed_utc"] = entry["created_utc"]
    return _pack(state, key), state


def close_record(raw, key, student_id):
    state = unpack(raw, key, student_id)
    if state.get("closed_utc"):
        return None, state
    state["closed_utc"] = _now()
    return _pack(state, key), state
