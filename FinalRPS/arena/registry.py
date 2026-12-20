"""通过 GitHub 文件版本原子更新每人的密文记录。正式报告只允许首次发布。"""
from base64 import b64decode, b64encode
from json import JSONDecodeError
import re
from time import sleep

from .protocol import check_student_id
from .upload import _api, _NotFound, UPSTREAM

BRANCH = "codex/rps-records"
MAX_RAW = 8 * 1024 * 1024
_REPO = f"repos/{UPSTREAM}"
_TRANSIENT = (RuntimeError, OSError, JSONDecodeError)


def _record(student_id):
    return f"records/RPS-{check_student_id(student_id).upper()}.json"


def _validate(raw):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_RAW:
        raise ValueError("记录必须是非空字节串，最大 8 MiB。")


def _read(path, branch):
    item = _api(f"{_REPO}/contents/{path}?ref={branch}")
    if (not isinstance(item, dict) or item.get("type") != "file" or item.get("target")
            or item.get("submodule_git_url") or item.get("path", path) != path
            or item.get("mode", "100644") != "100644"):
        raise ValueError("记录必须是指定路径的普通文件。")
    size, sha = item.get("size"), item.get("sha")
    if (type(size) is not int or not 0 < size <= MAX_RAW or not isinstance(sha, str)
            or not re.fullmatch("[0-9a-f]{40}", sha)):
        raise ValueError("记录的大小或 Git 版本无效。")
    if size > 1024 * 1024 or item.get("encoding") == "none":
        try:
            item = _api(f"{_REPO}/git/blobs/{sha}")
        except _NotFound:
            raise ValueError("无法读取指定版本的记录。") from None
        if not isinstance(item, dict) or item.get("sha") != sha or item.get("size") != size:
            raise ValueError("记录的版本或大小已变化。")
    if item.get("encoding") != "base64" or not isinstance(item.get("content"), str):
        raise ValueError("记录编码无效。")
    raw = b64decode("".join(item["content"].split()), validate=True)
    if len(raw) != size:
        raise ValueError("记录内容长度不匹配。")
    return raw, sha


def _write(path, branch, raw, sha=None):
    _validate(raw)
    # 新建时永远不带 sha，GitHub 会拒绝覆盖并发请求已创建的文件。
    body = {"branch": branch, "content": b64encode(raw).decode("ascii"),
            "message": f"FinalRPS · {path}"}
    if sha is not None:
        body["sha"] = sha
    _api(f"{_REPO}/contents/{path}", body, method="PUT")


def read(student_id):
    return _read(_record(student_id), BRANCH)


def create(student_id, raw):
    """仅新增。不得用新登记覆盖之前的次数和绑定。"""
    _write(_record(student_id), BRANCH, raw)


def update(student_id, transform):
    """冲突或回执丢失时重读。transform 须按请求编号去重，可返回 (None, 回执)。"""
    path = _record(student_id)
    for attempt in range(5):
        if attempt:
            sleep(2 ** (attempt - 1))
        try:
            raw, sha = read(student_id)
        except _NotFound:
            raise
        except _TRANSIENT:
            if attempt == 4:
                raise
            continue
        # 业务错误无需重试，尤其不能因为评测失败而反复运行同一模型。
        changed, result = transform(raw)
        if changed is None:
            return result
        try:
            _write(path, BRANCH, changed, sha)
            return result
        except _TRANSIENT:
            if attempt == 4:
                raise


def publish(student_id, report_bytes):
    """只写一次。同一份报告重发可恢复成功回执，任何不同内容都不能覆盖。"""
    _validate(report_bytes)
    path = f"FinalRPS/results/reports/RPS-{check_student_id(student_id).upper()}.md"
    for attempt in range(5):
        try:
            try:
                previous, _ = _read(path, "main")
            except _NotFound:
                _write(path, "main", report_bytes)
                return
            if previous != report_bytes:
                raise ValueError("此课程代号已有不同的正式报告，不能覆盖。")
            return
        except _TRANSIENT:
            if attempt == 4:
                raise
            sleep(2 ** attempt)
