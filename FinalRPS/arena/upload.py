"""只向 GitHub 发送校验过的设计报告，不读取或推送本地工作树。"""
from __future__ import annotations

from base64 import b64decode
import json
import re
import subprocess
from time import sleep
from urllib.parse import urlencode

from .protocol import canonical, digest
from .report import filename, render_report

UPSTREAM = "freemank1224/MLwithAI"
BASE = "main"
RECORDS = "FinalRPS/results/reports/"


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
    """提交、补传和教师检查均使用相同的验证规则和固定路径。"""
    content = render_report(report)
    if report["student_id"].lower() == "demo":
        raise ValueError("演示模型不可交作业。")
    return RECORDS + filename(report["student_id"]), content


def upload_report(report: dict) -> str:
    path, content = checked_record(report)
    title = f"猜拳 CNN 设计报告 · {report['student_id']} · {report['score']['total']:.2f} 分"
    login = _api("user")["login"]
    if not re.fullmatch(r"[A-Za-z0-9-]+", login):
        raise ValueError("GitHub 用户名无效。")
    owner, name = UPSTREAM.split("/")
    upstream = f"repos/{UPSTREAM}"
    repo = upstream
    if login.lower() != owner.lower():
        repo = f"repos/{login}/{name}"
        _ensure_fork(repo)

    # 同一份报告只交一次。网络中断时可复用上次创建的 PR 或分支。
    branch = f"codex/rps-{digest(report)[:24]}"
    query = urlencode({"head": f"{login}:{branch}", "base": BASE, "state": "all"})
    for pr in _api(f"{upstream}/pulls?{query}"):
        if pr["state"] == "open" or pr["merged_at"]:
            return pr["html_url"]
        # 自动收作业只把记录写入主分支，随后直接关闭 PR。
        try:
            stored = _api(f"{upstream}/contents/{path}?ref={BASE}")
        except _NotFound:
            stored = None
        if (isinstance(stored, dict) and stored.get("type") == "file"
                and stored.get("encoding") == "base64"
                and b64decode("".join(stored["content"].split()), validate=True) == content):
            return pr["html_url"]
        raise ValueError(f"相同提交已关闭，请联系教师。{pr['html_url']}")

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

    entry = {"path": path, "mode": "100644", "type": "blob", "content": content.decode("utf-8")}
    tree = _api(f"{repo}/git/trees", {"base_tree": base["commit"]["tree"]["sha"], "tree": [entry]})
    if existing:
        if existing["tree"]["sha"] != tree["sha"]:
            raise ValueError(f"分支 {branch} 与本次内容不符，请核对远端分支。")
    else:
        commit = _api(f"{repo}/git/commits", {"message": title, "tree": tree["sha"],
                                              "parents": [base["sha"]]})
        _api(f"{repo}/git/refs", {"ref": ref, "sha": commit["sha"]})
    head = branch if repo == upstream else f"{login}:{branch}"
    body = f"[查看设计报告](https://github.com/{login}/{name}/blob/{branch}/{path})"
    return _api(f"{upstream}/pulls", {"title": title, "head": head, "base": BASE,
                                     "draft": True, "body": body})["html_url"]
