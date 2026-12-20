"""每个课程代号对应一份可直接在 GitHub 阅读和核分的设计报告。"""
from collections import Counter
import json
from pathlib import Path

from .fixed import STATUS
from .protocol import (DEADLINE_MS, LABELS, MAX_BYTES, UNLOCK_POINTS, canonical, check_student_id,
                       is_hit, score, validate)

GESTURES = dict(zip(LABELS, ("石头", "布", "剪刀")))
START = b"\n```json\n"
END = b"\n```\n\n</details>\n"


def filename(student_id: str) -> str:
    return f"RPS-{check_student_id(student_id).upper()}.md"


def _settings(layer):
    values = []
    if "in" in layer:
        values.append(f"{layer['in']} → {layer['out']}")
    for key, name in (("kernel", "核"), ("stride", "步幅"), ("padding", "填充"),
                      ("dilation", "膨胀率"), ("output", "输出")):
        if key in layer:
            values.append(name + " " + "×".join(map(str, layer[key])))
    if "groups" in layer:
        values.append(f"分组 {layer['groups']}")
    if "p" in layer:
        values.append(f"丢弃概率 {layer['p']:.1%}")
    return "，".join(values) or "—"


def _design(design):
    layers, train = design["layers"], design["training"]
    convs = sum(layer["type"] == "Conv2d" for layer in layers)
    desc = "模型参数" if train else "ONNX 浮点初始化参数"
    lines = [
        "## 网络设计", "",
        f"输入为 64×64 的 RGB 图像，经过 {convs} 次二维卷积，最终输出石头、布、剪刀三类分数。"
        f"{desc}共 **{design['parameters']:,}** 个。", "",
        "| 顺序 | 网络层 | 主要配置 |", "|---:|---|---|",
    ]
    for i, layer in enumerate(layers, 1):
        lines.append(f"| {i} | {layer['type']} | {_settings(layer)} |")
    lines += ["", "## 训练与验证", ""]
    if not train:
        return lines + ["本次根据 ONNX 推理图整理网络结构。缺少匹配的训练记录，训练设置和验证成绩未知。"]
    lines += [
        f"使用 {train['optimizer']} 优化器和交叉熵损失，学习率为 {train['lr']}，"
        f"批大小为 {train['batch_size']}。共训练 {train['epochs']} 轮，"
        f"第 {train['best_epoch']} 轮验证准确率最高，达到 **{train['val_accuracy']:.2%}**。", "",
        "| 数据 | 石头 | 布 | 剪刀 | 总计 |", "|---|---:|---:|---:|---:|",
    ]
    for name, counts in (("训练", train["train_counts"]), ("验证", train["val_counts"])):
        lines.append(f"| {name} | {counts[0]} | {counts[1]} | {counts[2]} | {sum(counts)} |")
    return lines


def _analysis(rows):
    pairs = Counter((r["target"], r["prediction"]) for r in rows)
    lines = [
        "## 个人测试复盘", "",
        "下表按预测类别统计次数。现场测试还要满足稳定性和时限要求才能得分。", "",
        "| 真实手势 | 预测石头 | 预测布 | 预测剪刀 |", "|---|---:|---:|---:|",
    ]
    for target in LABELS:
        cells = " | ".join(str(pairs[target, label]) for label in LABELS)
        lines.append(f"| {GESTURES[target]} | {cells} |")
    lines.append("")
    errors = [(i, r) for i, r in enumerate(rows, 1) if r["target"] != r["prediction"]]
    if errors:
        i, row = max(errors, key=lambda x: x[1]["confidence"])
        a, b = row["target"], row["prediction"]
        lines.append(f"置信度最高的误判出现在第 {i} 次。真实手势为**{GESTURES[a]}**，"
                     f"模型以 {row['confidence']:.1%} 的置信度判为**{GESTURES[b]}**。"
                     f"这种误判共 {pairs[a, b]} 次。建议固定背景，改变手腕角度，复测这两类手势。")
    else:
        i, row = min(enumerate(rows, 1), key=lambda x: x[1]["confidence"])
        lines.append(f"本次个人测试分类全部正确。第 {i} 次的{GESTURES[row['target']]}置信度最低"
                     f"（{row['confidence']:.1%}），可更换背景和光照再测。")
    if rows[0]["stage"] != "photos":
        unstable = sum(not r["stable"] for r in rows)
        late = sum(r["stage"] == "speed" and r["latency_ms"] > DEADLINE_MS for r in rows)
        lines += ["", f"常规关有 {unstable} 次未连续稳定识别，极速关有 {late} 次超过 {DEADLINE_MS} 毫秒。"]
    return lines


def render_report(report: dict) -> bytes:
    validate(report)
    if report["design"] is None:
        raise ValueError("报告缺少网络设计，请重新测试。")
    s, h, rows = report["score"], report["hidden"], report["rows"]
    if h["status"] == "pending":
        raise ValueError("个人成绩只保存在本机，请完成教师测试后提交。")
    subtotal = score(report["mode"], rows)["total"]
    photos = report["mode"] == "photos"
    if photos:
        personal = f"个人验证照片命中 {s['correct']}/{s['count']}"
    else:
        stages = []
        for stage, name in (("normal", "常规"), ("speed", "极速")):
            group = [r for r in rows if r["stage"] == stage]
            stages.append(f"{name}命中 {sum(map(is_hit, group))}/{len(group)}")
        personal = "，".join(stages)
    if h["status"] == "ok":
        fixed = (f"普通 {h['normal_correct']}/{h['normal_count']}，困难 {h['hard_correct']}/"
                 f"{h['hard_count']}，总正确率 {h['accuracy_pct']:.2f}%")
    else:
        fixed = STATUS[h["status"]] + "，本次最高 75 分"
    lines = [
        f"# 猜拳 CNN 设计报告 · `{report['student_id']}`", "",
        f"**总分 {s['total']:.2f} / 100**　·　{report['created_utc'][:19].replace('T', ' ')} UTC", "",
        f"个人阶段 **{subtotal:.2f} / 75**（含速度和超时扣分）。教师测试解锁线为 {UNLOCK_POINTS} 分。", "",
        "| 评分项 | 测试结果 | 得分 |", "|---|---|---:|",
        f"| 个人测试 | {personal} | {s['personal_points']:.2f} / 60 |",
        f"| 固定测试 | {fixed} | {s['hidden_points']:.2f} / 25 |",
        f"| 推理速度 | 单帧耗时 P95 为 {s['p95_ms']} 毫秒 | {s['speed_points']:.2f} / 15 |",
        f"| 超时扣分 | P95 超过 {DEADLINE_MS} 毫秒扣 5 分 | 扣 {s['penalty']} 分 |", "",
        *_design(report["design"]), "", *_analysis(rows), "",
        "<details>", "<summary>核分记录（模型摘要、逐次预测与计分明细）</summary>", "",
    ]
    raw = "\n".join(lines).encode("utf-8") + START + canonical(report) + END
    if len(raw) > MAX_BYTES:
        raise ValueError("设计报告过大。")
    return raw


def parse_report(raw: bytes) -> dict:
    """仅信任能由校验后的核分记录逐字节生成的报告，拒绝额外正文和附件。"""
    if not 0 < len(raw) <= MAX_BYTES or not raw.endswith(END):
        raise ValueError("报告大小或格式无效。")
    _, marker, payload = raw[:-len(END)].rpartition(START)
    if not marker:
        raise ValueError("报告缺少核分记录。")
    try:
        report = json.loads(payload)
        expected = render_report(report)
    except (RecursionError, TypeError, OverflowError) as exc:
        raise ValueError("报告数据格式无效。") from exc
    if raw != expected:
        raise ValueError("设计报告正文与核分记录不一致。")
    return report


def read_report(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("请指定有效的 Markdown 设计报告。")
    return parse_report(path.read_bytes().replace(b"\r\n", b"\n"))
