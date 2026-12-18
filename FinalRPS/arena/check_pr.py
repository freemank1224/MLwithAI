"""教师在可信主分支运行。只读核对学生作业 PR，不检出或执行提交内容。"""
import argparse
from base64 import b64decode
import json
import re

from .protocol import MAX_BYTES
from .upload import BASE, RECORDS, UPSTREAM, _api, checked_record

_REPO = f"repos/{UPSTREAM}"


def _snapshot(number):
    pr = _api(f"{_REPO}/pulls/{number}")
    base = pr["base"]
    if (pr["state"] != "open" or base["ref"] != BASE
            or base["repo"]["full_name"].lower() != UPSTREAM.lower()):
        raise ValueError(f"只检查提交到 {UPSTREAM} 的 {BASE} 分支、仍开放的 PR。")
    if pr["changed_files"] != 1:
        raise ValueError("作业 PR 只能新增一份记录。")
    return pr["user"]["login"], base["sha"], pr["head"]["sha"]


def read_submission(number: int) -> tuple[str, str, dict]:
    if type(number) is not int or number < 1:
        raise ValueError("请输入正整数 PR 号。")
    author, base, head = _snapshot(number)
    # 使用两端的固定提交读取差异，避免跟随可能随时更新的学生分支。
    diff = _api(f"{_REPO}/compare/{base}...{head}")
    files = diff["files"]
    if len(files) != 1 or files[0]["status"] != "added":
        raise ValueError("作业 PR 只能新增一份记录。")
    path, sha = files[0]["filename"], files[0]["sha"]
    if not re.fullmatch(RECORDS + r"[a-f0-9]{64}\.json", path):
        raise ValueError("文件不在规定的作业记录路径。")

    commit = diff["commits"][-1]
    if commit["sha"] != head:
        raise ValueError("提交与 PR 版本不匹配。")
    tree = _api(f"{_REPO}/git/trees/{commit['commit']['tree']['sha']}?recursive=1")
    entry = next((item for item in tree["tree"] if item["path"] == path), None)
    if (tree["truncated"] or not entry or entry["type"] != "blob" or entry["mode"] != "100644"
            or entry["sha"] != sha or not 0 < entry["size"] <= MAX_BYTES):
        raise ValueError("无法确认提交为大小合规的普通文件。")
    blob = _api(f"{_REPO}/git/blobs/{sha}")
    if blob["sha"] != sha or blob["encoding"] != "base64" or blob["size"] != entry["size"]:
        raise ValueError("文件信息不一致。")
    raw = b64decode("".join(blob["content"].split()), validate=True)
    if len(raw) != entry["size"]:
        raise ValueError("实际文件长度不符。")
    report = json.loads(raw)
    expected_path, expected_content = checked_record(report)
    if raw != expected_content or path != expected_path:
        raise ValueError("记录格式或文件名摘要不符。")
    if _snapshot(number) != (author, base, head):
        raise ValueError("检查期间提交或主分支已更新，请重新检查。")
    return author, head, report


def check_pr(number: int) -> tuple[str, str, str, float]:
    author, head, report = read_submission(number)
    return author, report["student_id"], head, report["score"]["total"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, help="学生作业 PR 号")
    args = parser.parse_args()
    try:
        login, student, commit, total = check_pr(args.number)
    except OSError as exc:
        parser.exit(1, f"无法读取固定测试集。请检查教师本机 FinalRPS 下的 fixed.npz 和 fixed.sha256。{exc}\n")
    except (ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        parser.exit(1, f"检查未通过。{exc}\n")
    print(f"作业记录格式与计分一致。提交者 @{login}，课程代号 {student}，得分 {total:.2f}，审核提交 {commit}")
    print("合并前请核对课程代号和提交 SHA。")
