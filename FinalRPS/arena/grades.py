"""可选。拉取已合并的作业后，在 FinalRPS 中运行 python -m arena.grades。"""
import csv
import sys

from .protocol import ROOT, read_json
from .upload import checked_record
from .fixed import STATUS


def collect():
    rows = []
    for path in sorted((ROOT / "results" / "records").glob("*.json")):
        try:
            report = read_json(path)
            expected, raw = checked_record(report)
            if path.name != expected.split("/")[-1] or path.read_text(encoding="utf-8") != raw.decode():
                raise ValueError("文件名或内容不符合提交记录。")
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
                         "速度分", "超时扣分", "总分", "记录"])
        writer.writerows(rows)
    print(f"已汇总 {len(rows)} 份作业到 {dest}")
