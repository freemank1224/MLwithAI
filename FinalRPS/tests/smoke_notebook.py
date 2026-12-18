"""在临时副本中验收完整作业流程，不打开相机，不访问 GitHub。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import nbformat
from nbclient import NotebookClient
import numpy as np


def run(root, *args):
    result = subprocess.run([sys.executable, *map(str, args)], cwd=root,
                            stdout=subprocess.PIPE, text=True, check=True)
    print(result.stdout, end="")
    return result.stdout.strip()


def smoke(tmp):
    src = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(src))
    from arena import fixed as fixed_data
    from arena.report import read_report
    root = tmp / "course" / "FinalRPS"
    shutil.copytree(src / "arena", root / "arena", ignore=shutil.ignore_patterns("__pycache__"))
    notebook = nbformat.read(src / "train.ipynb", as_version=4)
    nbformat.validate(notebook)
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
    NotebookClient(notebook, kernel_name="rps-smoke", timeout=180,
                   resources={"metadata": {"path": str(root)}}).execute()
    assert sum("image/png" in o.get("data", {}) for c in notebook.cells
               for o in c.get("outputs", [])) >= 2
    print("Notebook 训练、两张诊断图和导出检查已完成。")
    run(root, "-m", "arena.freeze", "--webp")
    # 核对两个测试文件均只读。
    for filename in ("fixed.npz", "fixed.sha256"):
        assert not (root / filename).stat().st_mode & 0o200
    run(root, "arena/play_rps.py", "--photos", "--offline")
    local, = (root / "outbox").iterdir()
    assert local.name == "RPS-SMOKE-1.md"
    with patch.object(fixed_data, "ROOT", root):
        report = read_report(local)
    assert report["design"]["training"]["train_counts"] == [12] * 3
    assert report["design"]["training"]["val_counts"] == [3] * 3
    assert report["design"]["model_sha256"] == report["model_sha256"]
    assert "Conv2d" in local.read_text(encoding="utf-8")
    assert report["student_id"] == "Smoke-1" and len(report["rows"]) == 9
    assert report["hidden"]["count"] == 18 and report["hidden"]["status"] == "ok"
    reports = root / "results" / "reports"
    reports.mkdir(parents=True)
    shutil.copy(local, reports / local.name)
    run(root, "-m", "arena.grades")
    assert "Smoke-1" in (root / "results" / "grades.csv").read_text(encoding="utf-8-sig")
    fixed = root / "fixed.npz"
    fixed.chmod(0o600)
    fixed.write_bytes(b"changed")
    run(root, "arena/play_rps.py", "--photos", "--offline")
    assert list((root / "outbox").iterdir()) == [local]
    invalid = read_report(local)
    assert invalid["hidden"]["status"] == "invalid"
    assert invalid["score"]["total"] <= 75 and invalid["score"]["hidden_points"] == 0


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        smoke(Path(folder))
