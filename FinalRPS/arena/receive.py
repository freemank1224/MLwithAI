"""供课程主分支的 GitHub Actions 调用，只创建核对过的成绩文件。"""
from base64 import b64decode, b64encode
import json
import os
from pathlib import Path
from time import sleep

from .check_pr import read_submission
from .upload import BASE, UPSTREAM, _api, _NotFound, checked_record


def registered(login: str, student_id: str, roster: str) -> bool:
    # 仓库变量的每行是 GitHub 用户名=课程代号。未登记的 PR 保留给教师查看。
    return any(line.strip().lower() == f"{login}={student_id}".lower()
               for line in roster.splitlines())


def store_record(report: dict, number: int) -> str:
    path, raw = checked_record(report)
    endpoint = f"repos/{UPSTREAM}/contents/{path}"
    body = {"message": f"FinalRPS · 收取作业 #{number}", "branch": BASE,
            "content": b64encode(raw).decode("ascii")}
    # 不提供旧文件 SHA，绝不覆盖已有记录。并发交卷时重试分支更新冲突。
    for attempt in range(5):
        try:
            result = _api(endpoint, body, method="PUT")
            return result["content"]["html_url"]
        except RuntimeError:
            try:
                existing = _api(f"{endpoint}?ref={BASE}")
            except _NotFound:
                if attempt == 4:
                    raise RuntimeError("成绩写入未确认，请重试工作流。")
                sleep(2 ** attempt)
                continue
            if existing["type"] != "file" or b64decode(existing["content"]) != raw:
                raise ValueError("已有同名文件，内容不同，已停止写入。")
            return existing["html_url"]


def receive(event: dict, roster: str) -> str:
    pr = event["pull_request"]
    if event["repository"]["full_name"] != UPSTREAM or pr["base"]["ref"] != BASE:
        raise ValueError("只允许向课程主分支收取作业。")
    number = event["number"]
    login, head, report = read_submission(number)
    if login != pr["user"]["login"] or head != pr["head"]["sha"]:
        raise ValueError("提交已更新，请查看最新一次检查。")
    if not registered(login, report["student_id"], roster):
        return "账号和课程代号尚未登记，成绩保留在 PR 中，等待教师确认。"
    url = store_record(report, number)
    endpoint = f"repos/{UPSTREAM}/pulls/{number}"
    current = _api(endpoint)
    if current["state"] == "open" and current["head"]["sha"] == head:
        _api(endpoint, {"state": "closed"}, method="PATCH")
    return f"已收取成绩，记录见 {url}"


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
    print(receive(event, os.environ.get("RPS_STUDENTS", "")))
