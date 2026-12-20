"""收取私密报告。只处理已核验的 PR 文件，学生分支不执行、不合并。"""
import json
import os
from pathlib import Path
import sys

from . import attempts, ledger, registry
from .check_pr import read_submission
from .report import render_report
from .upload import BASE, UPSTREAM, _api


def receive(event, key):
    pr = event["pull_request"]
    if event["repository"]["full_name"] != UPSTREAM or pr["base"]["ref"] != BASE:
        raise ValueError("只允许向课程主分支提交。")
    number = event["number"]
    login, head, student, data = read_submission(number)
    if login != pr["user"]["login"] or head != pr["head"]["sha"]:
        raise ValueError("提交已更新。")
    state = registry.update(student, lambda raw: ledger.accept(raw, key, student, login, data))
    if state.get("closed_utc") and state["entries"]:
        registry.publish(student, render_report(attempts.best(state)["report"]))
    endpoint = f"repos/{UPSTREAM}/pulls/{number}"
    current = _api(endpoint)
    if current["state"] == "open" and current["head"]["sha"] == head:
        _api(endpoint, {"state": "closed"}, method="PATCH")
    return "已登记。可在本机查询个人回执。"


if __name__ == "__main__":
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        print(receive(event, os.environ["RPS_RECORD_KEY"].encode("ascii")))
    except Exception:
        # Actions 日志对全班公开，不回显身份、成绩、请求体或底层异常。
        sys.exit("未确认收录。请核对账号、一次码、报告和任务配置，原提交可安全重试。")
