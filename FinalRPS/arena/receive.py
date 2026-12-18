"""只在课程主分支按账号收取一份标准作业报告，历次提交保留在 Git 历史中。"""
from base64 import b64decode, b64encode
import json
import os
from pathlib import Path
import re
from time import sleep

from .check_pr import read_submission
from .upload import BASE, UPSTREAM, _api, checked_record

_REPO = f"repos/{UPSTREAM}"


def registered(login: str, student_id: str, roster: str) -> bool:
    # 名册每行 GitHub 账号=课程代号。账号或代号有多份不同绑定时交给教师确认。
    account, code = login.lower(), student_id.lower()
    matches = set()
    for line in roster.splitlines():
        name, sep, student = line.strip().lower().partition("=")
        if sep and (name.strip() == account or student.strip() == code):
            matches.add((name.strip(), student.strip()))
    return matches == {(account, code)}


def store_record(report: dict, number: int, login: str, head: str) -> str:
    path, raw = checked_record(report)
    endpoint = f"{_REPO}/contents/{path}"
    for attempt in range(5):
        body = {"message": f"FinalRPS · 收取作业 #{number} · @{login}", "branch": BASE,
                "content": b64encode(raw).decode("ascii")}
        # 用同一次主分支提交的账号、PR 号和文件版本，不能用学生设备的时间判断先后。
        history = _api(f"{_REPO}/commits?sha={BASE}&path={path}&per_page=1")
        if history:
            last = history[0]
            marker = re.fullmatch(r"FinalRPS · 收取作业 #(\d+) · @([a-zA-Z0-9-]+)",
                                  last["commit"]["message"].strip())
            if not marker or marker[2].lower() != login.lower():
                raise ValueError("旧报告的提交账号不符或未确认，请教师核对。")
            previous = _api(f"{endpoint}?ref={last['sha']}")
            if previous["type"] != "file" or previous["encoding"] != "base64":
                raise ValueError("旧报告文件类型异常，请教师核对。")
            if b64decode("".join(previous["content"].split()), validate=True) == raw:
                return previous["html_url"]
            if int(marker[1]) >= number:
                raise ValueError("此 PR 已过期，不能覆盖新报告。")
            if _api(f"{_REPO}/compare/{last['sha']}...{head}")["status"] != "ahead":
                raise ValueError("此 PR 没有基于最新报告，请重新提交。")
            body["sha"] = previous["sha"]

        # 首交省略 sha，更新指定旧文件的 blob SHA。若并发写入冲突，重读并重新核对归属。
        try:
            result = _api(endpoint, body, method="PUT")
            return result["content"]["html_url"]
        except RuntimeError:
            if attempt == 4:
                raise
            sleep(2 ** attempt)


def receive(event: dict, roster: str) -> str:
    pr = event["pull_request"]
    if event["repository"]["full_name"] != UPSTREAM or pr["base"]["ref"] != BASE:
        raise ValueError("只允许向课程主分支收取作业。")
    number = event["number"]
    login, head, report = read_submission(number)
    if login != pr["user"]["login"] or head != pr["head"]["sha"]:
        raise ValueError("提交已更新，请查看最新一次检查。")
    if not registered(login, report["student_id"], roster):
        return "账号和课程代号未唯一登记，报告保留在 PR 中，等待教师确认。"
    url = store_record(report, number, login, head)
    endpoint = f"{_REPO}/pulls/{number}"
    current = _api(endpoint)
    if current["state"] == "open" and current["head"]["sha"] == head:
        _api(endpoint, {"state": "closed"}, method="PATCH")
    return f"已收取作业报告，见 {url}"


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
    print(receive(event, os.environ.get("RPS_STUDENTS", "")))
