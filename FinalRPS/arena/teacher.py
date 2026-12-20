"""只在教师发码机上运行。登记学生、导出成绩、提前结束测试并发布最高分。"""
import argparse
from contextlib import closing
import csv
from io import StringIO
from json import JSONDecodeError
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile

from . import attempts, protocol, registry
from .ledger import close_record, enroll, unpack
from .protocol import ROOT, check_student_id
from .report import render_report


def _store(path, data):
    """以仅当前用户可读写的临时文件替换，避免留下半份名单或成绩表。"""
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _issue(db, folder, key, student, login):
    student = check_student_id(student).upper()
    login = login.lower()
    dest = folder / "codes" / f"RPS-{student}.txt"
    # 先持久化绑定及待发送的密文。断网或收到超时后只能续传原件。
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT student, login, pending FROM roster WHERE student=? OR login=?",
                         (student, login)).fetchone()
        if row:
            if row[:2] != (student, login):
                raise ValueError("课程代号或 GitHub 账号已绑定，不能重新分配。")
            if not dest.is_file() or dest.is_symlink():
                raise ValueError("已登记的发码文件缺失或异常，请恢复教师备份。")
            raw = row[2]
            if raw is None:
                print("已登记，沿用原一次码", dest)
                return
        else:
            if dest.exists() or dest.is_symlink():
                raise ValueError("已有一次码文件，请核对教师名册备份。")
            password = (folder / "teacher-password.txt").read_text(encoding="ascii").strip()
            if not password:
                raise ValueError("缺少教师测试包密码。")
            raw, codes = enroll(student, login, password, key)
            db.execute("INSERT INTO roster VALUES (?,?,?)", (student, login, raw))
            lines = [f"{student}  @{login}", *codes]
            _store(dest, ("\n".join(lines) + "\n").encode("ascii"))
    try:
        registry.create(student, raw)
    except (RuntimeError, OSError, JSONDecodeError):
        # 上一次创建可能已成功，仅回执丢失。禁止改写已有的正式记录。
        try:
            existing, _ = registry.read(student)
        except (RuntimeError, OSError, JSONDecodeError):
            raise RuntimeError(f"{student} 登记尚未确认。请原样重试发码命令，暂勿发放。") from None
        if existing != raw:
            raise ValueError(f"{student} 远端已有不同的记录。请核对备份，暂勿发放。")
    with db:
        db.execute("UPDATE roster SET pending=NULL WHERE student=?", (student,))
    print("登记完成，请私下发放", dest)


def _roster(args):
    if args.roster:
        if args.student or args.login:
            raise ValueError("批量登记时请只指定 --roster 名册路径。")
        pairs = []
        for line in args.roster.read_text(encoding="utf-8-sig").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                login, sep, student = line.partition("=")
                if not sep or not login.strip() or not student.strip():
                    raise ValueError("名册每行填写 GitHub用户名=课程代号。")
                pairs.append((student.strip(), login.strip()))
        if pairs:
            return pairs
    elif args.student and args.login:
        return [(args.student, args.login)]
    raise ValueError("请输入课程代号和 GitHub 用户名，或用 --roster 指定非空名册。")


def _export(students, key, dest):
    has_labels = (ROOT / "fixed.npz").is_file()
    if not has_labels:
        print("本机缺少 fixed.npz，只能复算公式，无法逐张核对教师测试。", file=sys.stderr)
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(["课程代号", "GitHub", "第几次", "测试时间 UTC", "个人阶段 /75", "教师测试 /25",
                     "总分 /100", "最高分", "模型 SHA-256", "使用第几个码", "复核"])
    errors = 0
    for student, login in students:
        fields = [("'" if name.startswith("-") else "") + name for name in (student, login)]
        try:
            raw, _ = registry.read(student)
            state = unpack(raw, key, student)
            if state["login"] != login:
                raise ValueError("账号不匹配。")
            winner = attempts.best(state)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            print(f"{student} 无法读取或核验正式记录。", file=sys.stderr)
            writer.writerow(fields + [""] * 8 + ["记录异常"])
            errors += 1
            continue
        if not winner:
            writer.writerow(fields + [""] * 8 + ["未测试"])
        used = set()
        for n, entry in enumerate(state["entries"], 1):
            try:
                report = entry["report"]
                protocol.validate(report)
                slot = entry["code_index"]
                if (report["student_id"].upper() != student or entry["attempt"] != n
                        or type(slot) is not int or not 0 <= slot < attempts.MAX_ATTEMPTS or slot in used
                        or report["hidden"]["status"] != "ok"
                        or report["created_utc"] != entry["created_utc"]
                        or report["model_sha256"] != entry["model_sha256"]
                        or report["score"]["total"] != entry["total"]
                        or report["score"]["hidden_points"] != entry["hidden_points"]
                        or protocol.score(report["mode"], report["rows"])["total"] != entry["personal_points"]):
                    raise ValueError("成绩摘要与报告不符。")
                used.add(slot)
                writer.writerow(fields + [n, entry["created_utc"], entry["personal_points"],
                                          entry["hidden_points"], entry["total"], "是" if entry is winner else "",
                                          entry["model_sha256"], slot + 1, "通过" if has_labels else "仅复算公式"])
            except (OSError, ValueError, KeyError, TypeError):
                errors += 1
                print(f"{student} 第 {n} 次正式测试复核失败。", file=sys.stderr)
                writer.writerow(fields + [n] + [""] * 7 + ["复核失败"])
    _store(dest, buf.getvalue().encode("utf-8-sig"))
    print("已导出教师成绩表", dest)
    return int(errors > 0)


def _close(student, login, key):
    def transform(raw):
        changed, state = close_record(raw, key, student)
        if state["login"] != login:
            raise ValueError("远端账号与教师名册不一致，已停止封账。")
        return changed, state

    state = registry.update(student, transform)
    winner = attempts.best(state)
    if winner:
        registry.publish(student, render_report(winner["report"]))
        print(student, "测试已结束，已发布最高分报告。")
    else:
        print(student, "测试已结束，暂无成绩。")


def _run(args):
    folder = ROOT / "private"
    db_file = folder / "roster.sqlite3"
    if any(p.is_symlink() for p in (folder, folder / "codes", db_file,
                                    folder / "record.key", folder / "teacher-password.txt")):
        raise ValueError("教师名册和目录不能使用符号链接。")
    key = (folder / "record.key").read_bytes().strip()
    if not db_file.exists() and any((folder / "codes").glob("RPS-*.txt")):
        raise ValueError("已有发码文件但缺少名册，请先恢复 roster.sqlite3 备份。")
    db_file.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(db_file)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS roster (student TEXT PRIMARY KEY, login TEXT UNIQUE, pending BLOB)")
        if args.action == "issue":
            (folder / "codes").mkdir(mode=0o700, exist_ok=True)
            for student, login in _roster(args):
                _issue(db, folder, key, student, login)
            return 0
        students = list(db.execute("SELECT student,login FROM roster WHERE pending IS NULL ORDER BY student"))
    if not students:
        raise ValueError("没有已完成登记的学生。请先发码或重试尚未完成的登记。")
    if args.action == "export":
        return _export(students, key, folder / "attempts.csv")
    if not args.all:
        student = check_student_id(args.student).upper()
        students = [pair for pair in students if pair[0] == student]
        if not students:
            raise ValueError("该课程代号尚未完成登记。")
    for student, login in students:
        _close(student, login, key)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    issue = sub.add_parser("issue", help="为指定学生登记并生成五个一次码")
    issue.add_argument("student", nargs="?")
    issue.add_argument("login", nargs="?")
    issue.add_argument("--roster", type=Path, help="名册文件，每行 GitHub用户名=课程代号")
    sub.add_parser("export", help="从正式记录导出教师成绩表")
    close = sub.add_parser("close", help="提前结束测试并发布最高分报告，不能撤销")
    group = close.add_mutually_exclusive_group(required=True)
    group.add_argument("student", nargs="?")
    group.add_argument("--all", action="store_true")
    try:
        return _run(parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"未完成。{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
