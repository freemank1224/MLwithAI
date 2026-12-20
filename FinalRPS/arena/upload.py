"""向 GitHub 投递一份加密记录，不读取或推送本地工作树。"""
from __future__ import annotations

from base64 import b64decode, urlsafe_b64encode
from hashlib import sha256
import json
import re
import subprocess
from time import sleep
from urllib.parse import urlencode

from .protocol import canonical, check_student_id
from .report import filename, render_report

UPSTREAM = "freemank1224/MLwithAI"
BASE = "main"
RECORDS = "FinalRPS/results/reports/"
INBOX = "FinalRPS/inbox/"
MAX_PACKET = 400 * 1024


class _NotFound(RuntimeError):
    """仅 GitHub 的 HTTP 404 表示个人仓库可能尚未创建。"""


def _api(endpoint, body=None, *, method="POST"):
    cmd = ["gh", "api", "--hostname", "github.com", endpoint]
    if body is not None:
        cmd.extend(["--method", method, "--input", "-"])
    try:
        result = subprocess.run(cmd, input=canonical(body) if body is not None else b"",
                                capture_output=True, timeout=45)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("请安装 GitHub CLI，执行 gh auth login 并检查网络。") from exc
    if result.returncode:
        error = result.stderr.decode("utf-8", "replace").strip()[:350]
        if re.search(r"\bHTTP 404\b", error) or re.search(rb'"status"\s*:\s*"404"', result.stdout):
            raise _NotFound(f"GitHub 找不到 {endpoint}。{error}")
        raise RuntimeError(f"GitHub 请求失败，请检查登录、网络和权限。{error}")
    return json.loads(result.stdout)


def _ensure_fork(repo: str) -> None:
    for attempt in range(6):
        if attempt:
            sleep(1)
        try:
            info = _api(repo)
            parent = (info.get("parent") or {}).get("full_name", "")
            if parent.lower() != UPSTREAM.lower():
                raise ValueError(f"个人账号已有同名仓库，来源与 {UPSTREAM} 不符，已停止上传。")
            if attempt:
                # 新 Fork 的仓库信息可能比 Git 对象先就绪。
                _api(f"{repo}/branches/{BASE}")
            return
        except _NotFound:
            if not attempt:
                _api(f"repos/{UPSTREAM}/forks", {"default_branch_only": True})
    raise RuntimeError("GitHub 仍在准备个人 Fork，请稍后补传。")


def checked_record(report: dict) -> tuple[str, bytes]:
    """教师发布最终报告时使用固定的公开路径。"""
    content = render_report(report)
    if report["student_id"].lower() == "demo":
        raise ValueError("演示模型不可交作业。")
    return RECORDS + filename(report["student_id"]), content


def check_packet(packet: bytes) -> None:
    """收发双方先检查一行密文的外层格式。只有收取端可以核验投递凭证。"""
    if not isinstance(packet, bytes) or len(packet) > MAX_PACKET:
        raise ValueError("投递文件过大或类型无效。")
    match = re.fullmatch(rb"RPS4\.[0-9a-f]{64}\.([A-Za-z0-9_-]+={0,2})\n", packet)
    if not match:
        raise ValueError("请使用当前版本生成的加密投递文件。")
    encoded = match[1]
    raw = b64decode(encoded, altchars=b"-_", validate=True)
    # Fernet v0x80 的头部和认证码共 57 字节，密文含至少一个 16 字节块。
    if (len(raw) < 73 or raw[0] != 0x80 or (len(raw) - 57) % 16
            or urlsafe_b64encode(raw) != encoded):
        raise ValueError("投递文件中的加密令牌无效。")


def upload_packet(student_id: str, packet: bytes, login: str) -> str:
    check_packet(packet)
    student_id = check_student_id(student_id).upper()
    if student_id == "DEMO":
        raise ValueError("演示模型不可交作业。")
    if not isinstance(login, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,39}", login):
        raise ValueError("GitHub 用户名无效。")
    if _api("user")["login"].lower() != login.lower():
        raise ValueError("当前 GitHub 账号与测试账号不符，请切换账号后重试。")
    path = INBOX + filename(student_id)
    tag = sha256(packet).hexdigest()[:24]
    title = f"猜拳 CNN 加密提交 · {tag}"
    owner, name = UPSTREAM.split("/")
    upstream = f"repos/{UPSTREAM}"
    repo = upstream
    if login.lower() != owner.lower():
        repo = f"repos/{login}/{name}"
        _ensure_fork(repo)

    # 同一密文重试复用原 PR。是否已计入成绩，以教师端签发的回执为准。
    branch = f"codex/rps-{tag}"
    query = urlencode({"head": f"{login}:{branch}", "base": BASE, "state": "all"})
    for pr in _api(f"{upstream}/pulls?{query}"):
        return pr["html_url"]

    ref = f"refs/heads/{branch}"
    refs = _api(f"{repo}/git/matching-refs/heads/{branch}")
    base = _api(f"{upstream}/commits/{BASE}")
    existing = None
    for item in refs:
        if item["ref"] == ref:
            existing = _api(f"{repo}/git/commits/{item['object']['sha']}")
            if len(existing["parents"]) != 1:
                raise ValueError("远端分支与作业提交不符。")
            parent = existing["parents"][0]["sha"]
            if parent != base["sha"]:
                comparison = _api(f"{upstream}/compare/{parent}...{base['sha']}")
                if comparison["status"] != "ahead":
                    raise ValueError("原作业分支未从上游主分支创建。")
                base = _api(f"{upstream}/commits/{parent}")
            break

    entry = {"path": path, "mode": "100644", "type": "blob", "content": packet.decode("ascii")}
    tree = _api(f"{repo}/git/trees", {"base_tree": base["commit"]["tree"]["sha"], "tree": [entry]})
    if existing:
        if existing["tree"]["sha"] != tree["sha"]:
            raise ValueError(f"分支 {branch} 与本次内容不符，请核对远端分支。")
    else:
        commit = _api(f"{repo}/git/commits", {"message": title, "tree": tree["sha"],
                                              "parents": [base["sha"]]})
        _api(f"{repo}/git/refs", {"ref": ref, "sha": commit["sha"]})
    head = branch if repo == upstream else f"{login}:{branch}"
    body = "本次投递仅供课程程序收取，请勿合并。"
    return _api(f"{upstream}/pulls", {"title": title, "head": head, "base": BASE,
                                     "draft": True, "body": body})["html_url"]
