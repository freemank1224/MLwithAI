"""在可信主分支只读核对 PR 结构，不检出或执行学生提交的内容。"""
import argparse
from base64 import b64decode
import re

from .upload import BASE, INBOX, MAX_PACKET, UPSTREAM, _api, check_packet

_REPO = f"repos/{UPSTREAM}"


def _snapshot(number):
    pr = _api(f"{_REPO}/pulls/{number}")
    base = pr["base"]
    if (pr["state"] != "open" or base["ref"] != BASE
            or base["repo"]["full_name"].lower() != UPSTREAM.lower()):
        raise ValueError(f"只检查提交到 {UPSTREAM} 的 {BASE} 分支、仍开放的 PR。")
    if pr["changed_files"] != 1:
        raise ValueError("作业 PR 只能新增一份加密记录。")
    login = pr["user"]["login"]
    if not re.fullmatch(r"[A-Za-z0-9-]{1,39}", login):
        raise ValueError("GitHub 用户名无效。")
    return login, base["sha"], pr["head"]["sha"]


def read_submission(number: int) -> tuple[str, str, str, bytes]:
    if type(number) is not int or number < 1:
        raise ValueError("请输入正整数 PR 号。")
    author, base, head = _snapshot(number)
    # 使用两端的固定提交读取差异，避免跟随可能随时更新的学生分支。
    diff = _api(f"{_REPO}/compare/{base}...{head}")
    files = diff["files"]
    if (len(files) != 1 or files[0]["status"] != "added"
            or "previous_filename" in files[0]):
        raise ValueError("作业 PR 只能新增一份加密记录，不得改名。")
    path, sha = files[0]["filename"], files[0]["sha"]
    match = re.fullmatch(re.escape(INBOX) + r"RPS-([A-Z0-9_-]{1,32})\.md", path)
    if not match or match[1] == "DEMO":
        raise ValueError("文件不在规定的加密投递路径或课程代号无效。")

    commit = diff["commits"][-1]
    if commit["sha"] != head:
        raise ValueError("提交与 PR 版本不匹配。")
    tree = _api(f"{_REPO}/git/trees/{commit['commit']['tree']['sha']}?recursive=1")
    entry = next((item for item in tree["tree"] if item["path"] == path), None)
    if (tree["truncated"] or not entry or entry["type"] != "blob" or entry["mode"] != "100644"
            or entry["sha"] != sha or not 0 < entry["size"] <= MAX_PACKET):
        raise ValueError("无法确认提交为大小合规的普通文件。")
    blob = _api(f"{_REPO}/git/blobs/{sha}")
    if blob["sha"] != sha or blob["encoding"] != "base64" or blob["size"] != entry["size"]:
        raise ValueError("文件信息不一致。")
    raw = b64decode("".join(blob["content"].split()), validate=True)
    if len(raw) != entry["size"]:
        raise ValueError("实际文件长度不符。")
    check_packet(raw)
    # 其他提交也可能推进 main，只需确认本 PR 的作者和头部提交未变。
    current_author, _, current_head = _snapshot(number)
    if (current_author, current_head) != (author, head):
        raise ValueError("检查期间提交已更新，请重新检查。")
    return author, head, match[1], raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, help="学生作业 PR 号")
    args = parser.parse_args()
    try:
        login, commit, student, _ = read_submission(args.number)
    except (ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        parser.exit(1, f"检查未通过。{exc}\n")
    print(f"加密投递格式检查通过。提交者 @{login}，课程代号 {student}，审核提交 {commit}")
    print("是否计入成绩以收取端回执为准。请勿合并投递 PR。")
