"""在临时副本中验收完整作业流程，不打开相机，不访问 GitHub。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import indent
from unittest.mock import patch

import cv2
import nbformat
from nbclient import NotebookClient
import numpy as np
import onnx


def run(root, *args):
    result = subprocess.run([sys.executable, *map(str, args)], cwd=root,
                            stdout=subprocess.PIPE, text=True, check=True)
    print(result.stdout, end="")
    return result.stdout.strip()


def execute(root, filename, notebook, *, password=None):
    nbformat.validate(notebook)
    nbformat.write(notebook, root / filename)
    env = os.environ.copy()
    if password is not None:
        # 只在测试内核中代答密码框，口令不会拼入单元格源码或命令行。
        env["RPS_SMOKE_PASSWORD"] = password
        cell, = [c for c in notebook.cells if c.id == "teacher"]
        original = cell.source
        cell.source = ('import os\nfrom unittest.mock import patch\n'
                       'with patch("getpass.getpass", return_value=os.environ.pop("RPS_SMOKE_PASSWORD")) as prompt:\n'
                       + indent(original, "    ") + '\nassert prompt.call_count == 1')
    NotebookClient(notebook, kernel_name="rps-smoke", timeout=180,
                   resources={"metadata": {"path": str(root)}}).execute(env=env)
    if password is not None:
        cell.source = original
        nbformat.write(notebook, root / filename)
        reopened = nbformat.read(root / filename, as_version=4)
        assert password not in nbformat.writes(reopened)


def check_encrypted(root, student):
    from arena import fixed as fixed_data
    from arena.report import read_report

    run(root, "-m", "arena.seal")
    password = (root / "private" / "teacher-password.txt").read_text(encoding="ascii").strip()
    assert password
    # 学生副本中不放教师原图、明文包、密码、成绩或旧模型。
    for name in ("arena", "data"):
        shutil.copytree(root / name, student / name, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "fixed.enc").rename(student / "fixed.enc")
    shutil.copy(root / "fixed.sha256", student / "fixed.sha256")
    execute(student, "train.ipynb", nbformat.read(root / "train.ipynb", as_version=4))
    record = json.loads((student / "submissions" / "Smoke-1" / "personal.json").read_bytes())
    assert record["hidden"]["status"] == "pending"
    assert not list((student / "outbox").glob("*.md"))
    teacher = nbformat.read(root / "teacher_test.ipynb", as_version=4)
    execute(student, "teacher_test.ipynb", teacher, password=password)
    local, = (student / "outbox").iterdir()
    with patch.object(fixed_data, "ROOT", root):
        report = read_report(local)
    assert local.name == "RPS-SMOKE-1.md" and password not in local.read_text(encoding="utf-8")
    assert report["hidden"]["status"] == "ok" and report["hidden"]["count"] == 18
    assert report["model_sha256"] == record["model_sha256"] and report["rows"] == record["rows"]
    assert not (student / "hidden").exists() and not (student / "private").exists()
    assert not list(student.rglob("*.npz")) and not list(student.rglob("*.webp"))
    print("加密包通过两阶段验收，教师端已核分。学生副本未留下明文测试包、教师图片或密码。")


def check_rejection(root, path, modified):
    original = path.read_bytes()
    try:
        path.write_bytes(modified)
        result = subprocess.run([sys.executable, "arena/play_rps.py", "--teacher", "--offline"],
                                cwd=root, capture_output=True, text=True, timeout=60)
        assert result.returncode == 1 and "Traceback" not in result.stderr, result
        assert not list((root / "outbox").glob("*.md"))
    finally:
        path.write_bytes(original)


def smoke(tmp):
    src = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(src))
    from arena import fixed as fixed_data
    from arena.report import read_report
    root = tmp / "course" / "FinalRPS"
    shutil.copytree(src / "arena", root / "arena", ignore=shutil.ignore_patterns("__pycache__"))
    notebook = nbformat.read(src / "train.ipynb", as_version=4)
    editable = [c for c in notebook.cells if c.metadata.get("editable", True)]
    assert [c.id for c in editable] == ["identity", "student-cnn"]
    editable[0].source = 'STUDENT_ID = "Smoke-1"'
    # 带随机噪声的色块只检查读图、训练与上传前的接口，不代表手势识别率。
    rng = np.random.default_rng(2026)
    for group in ("data/train", "data/val", "hidden/normal", "hidden/hard"):
        for channel, label in enumerate(("rock", "paper", "scissors")):
            folder = root / group / label
            folder.mkdir(parents=True)
            for number in range(12 if group.endswith("train") else 3):
                frame = rng.integers(0, 35, (80, 120, 3), dtype=np.uint8)
                frame[10:70, 30:90, channel] += 120
                ext = ".webp" if group.startswith("hidden/") else ".png"
                cv2.imencode(ext, frame)[1].tofile(folder / f"{number}{ext}")

    kernels = tmp / "jupyter" / "kernels" / "rps-smoke"
    kernels.mkdir(parents=True)
    (kernels / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "RPS smoke", "language": "python",
    }), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(tmp / "jupyter")
    execute(root, "train.ipynb", notebook)
    assert sum("image/png" in o.get("data", {}) for c in notebook.cells
               for o in c.get("outputs", [])) >= 2
    folder = root / "submissions" / "Smoke-1"
    personal = folder / "personal.json"
    record = json.loads(personal.read_bytes())
    assert record["student_id"] == "Smoke-1" and len(record["rows"]) == 9
    assert record["hidden"]["status"] == "pending" and 60 <= record["score"]["total"] <= 75
    assert not list((root / "outbox").glob("*.md")) and not (root / "fixed.npz").exists()
    print("训练、诊断图、模型导出和个人测试通过，尚未生成正式报告。")
    run(root, "-m", "arena.freeze", "--webp")
    # 核对两个测试文件均只读。
    for filename in ("fixed.npz", "fixed.sha256"):
        assert not (root / filename).stat().st_mode & 0o200
    # 换成结构有效但内容不同的 ONNX，或仅改写个人成绩，都应在教师测试前被拒绝。
    model = folder / "model.onnx"
    changed = onnx.load(model)
    changed.doc_string = "changed"
    check_rejection(root, model, changed.SerializeToString())
    altered = json.loads(personal.read_bytes())
    altered["score"]["total"] -= 1
    check_rejection(root, personal, json.dumps(altered).encode())

    teacher = nbformat.read(src / "teacher_test.ipynb", as_version=4)
    switch, = [c for c in teacher.cells if c.cell_type == "code" and "OFFLINE = False" in c.source]
    switch.source = switch.source.replace("OFFLINE = False", "OFFLINE = True")
    execute(root, "teacher_test.ipynb", teacher)
    local, = (root / "outbox").iterdir()
    assert local.name == "RPS-SMOKE-1.md"
    with patch.object(fixed_data, "ROOT", root):
        report = read_report(local)
    assert report["design"]["training"]["train_counts"] == [12] * 3
    assert report["design"]["training"]["val_counts"] == [3] * 3
    assert report["design"]["model_sha256"] == report["model_sha256"]
    for key in ("model_sha256", "student_id", "mode", "design", "rows"):
        assert report[key] == record[key], key
    assert "Conv2d" in local.read_text(encoding="utf-8")
    assert report["student_id"] == "Smoke-1" and len(report["rows"]) == 9
    assert report["hidden"]["count"] == 18 and report["hidden"]["status"] == "ok"
    reports = root / "results" / "reports"
    reports.mkdir(parents=True)
    shutil.copy(local, reports / local.name)
    run(root, "-m", "arena.grades")
    assert "Smoke-1" in (root / "results" / "grades.csv").read_text(encoding="utf-8-sig")
    check_encrypted(root, tmp / "student" / "FinalRPS")
    fixed = root / "fixed.npz"
    fixed.chmod(0o600)
    fixed.write_bytes(b"changed")
    run(root, "arena/play_rps.py", "--photos", "--offline")
    assert list((root / "outbox").iterdir()) == [local]
    with patch.object(fixed_data, "ROOT", root):
        invalid = read_report(local)
    assert invalid["hidden"]["status"] == "invalid"
    assert invalid["score"]["total"] <= 75 and invalid["score"]["hidden_points"] == 0


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        smoke(Path(folder))
