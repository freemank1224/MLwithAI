"""可选。拉取已合并的作业后，在 FinalRPS 中运行 python -m arena.grades。"""
import csv
import sys

from .protocol import ROOT
from .report import filename, read_report
from .fixed import STATUS


def collect():
    rows = []
    for path in sorted((ROOT / "results" / "reports").glob("*.md")):
        try:
            report = read_report(path)
            if path.name != filename(report["student_id"]) or report["student_id"].lower() == "demo":
                raise ValueError("设计报告文件名或课程代号无效。")
        except (ValueError, OSError, TypeError) as exc:
            print(f"跳过 {path.name}。{exc}", file=sys.stderr)
            continue
        s, hidden = report["score"], report["hidden"]
        rows.append([report["student_id"], report["created_utc"], s["personal_points"],
                     STATUS[hidden["status"]], hidden.get("accuracy_pct", ""), s["hidden_points"],
                     s["speed_points"], s["penalty"], s["total"], path.name])
    return sorted(rows)


if __name__ == "__main__":
    rows = collect()
    dest = ROOT / "results" / "grades.csv"
    with dest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["课程代号", "时间 UTC", "个人分", "固定测试", "固定正确率 %", "固定分",
                         "速度分", "超时扣分", "总分", "设计报告"])
        writer.writerows(rows)
    print(f"已汇总 {len(rows)} 份作业到 {dest}")
