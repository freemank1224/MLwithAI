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
import onnx


def run(root, *args):
    result = subprocess.run([sys.executable, *map(str, args)], cwd=root,
                            stdout=subprocess.PIPE, text=True, check=True)
    print(result.stdout, end="")
    return result.stdout.strip()


def execute(root, filename, notebook, *, setup=None, code=None):
    nbformat.validate(notebook)
    nbformat.write(notebook, root / filename)
    env = os.environ.copy()
    if setup:
        env["RPS_SMOKE_CODE"] = code
        notebook.cells.insert(0, nbformat.v4.new_code_cell(setup))
    NotebookClient(notebook, kernel_name="rps-smoke", timeout=180,
                   resources={"metadata": {"path": str(root)}}).execute(env=env)
    if setup:
        notebook.cells.pop(0)
        nbformat.write(notebook, root / filename)
        assert code not in nbformat.writes(notebook)
        assert "已收录 1/5" in nbformat.writes(notebook), notebook.cells[-1].outputs


# 本段只注入临时验收内核。用本地文件模拟 GitHub 的读写，禁止访问真实账户。
FAKE_REMOTE = """
import os, getpass
from pathlib import Path
from arena import ledger, registry, upload
from unittest.mock import Mock
base = Path.cwd().parent
remote = base / "remote.json"
from arena import submit
submit.getpass = Mock(getpass=Mock(return_value=os.environ.pop("RPS_SMOKE_CODE")))
def api(endpoint, *args, **kwargs):
    assert endpoint == "user"
    return {"login": "tester"}
def deposit(student, packet, login):
    assert not (base / "packet").exists()
    (base / "packet").write_bytes(packet)
    changed, state = ledger.accept(remote.read_bytes(), (base / "temp.key").read_bytes(),
                                   student, login, packet)
    remote.write_bytes(changed)
    return "test"
upload._api = api
registry.read = lambda student: (remote.read_bytes(), "version")
upload.upload_packet = deposit
"""


def check_encrypted(root, student):
    from cryptography.fernet import Fernet
    from arena import fixed, ledger, attempts
    from arena.report import read_report, render_report

    run(root, "-m", "arena.seal")
    password = (root / "private" / "teacher-password.txt").read_text(encoding="ascii").strip()
    for name in ("arena", "data"):
        shutil.copytree(root / name, student / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(root / "fixed.enc", student / "fixed.enc")
    shutil.copy(root / "fixed.sha256", student / "fixed.sha256")
    execute(student, "train.ipynb", nbformat.read(root / "train.ipynb", as_version=4))
    record = json.loads((student / "submissions" / "Smoke-1" / "personal.json").read_bytes())
    assert record["hidden"]["status"] == "pending"
    key = Fernet.generate_key()
    with patch.object(ledger, "ROOT", root):
        raw, codes = ledger.enroll("Smoke-1", "tester", password, key)
    remote = student.parent / "remote.json"
    remote.write_bytes(raw)
    (student.parent / "temp.key").write_bytes(key)
    teacher = nbformat.read(root / "teacher_test.ipynb", as_version=4)
    execute(student, "teacher_test.ipynb", teacher, setup=FAKE_REMOTE, code=codes[0])
    assert password not in nbformat.writes(teacher)
    assert not (student / "hidden").exists() and not (student / "private").exists()
    for pattern in ("*.npz", "*.webp", "*.packet", "*.md"):
        assert not list(student.rglob(pattern))
    data = (student.parent / "packet").read_bytes()
    for secret in (password.encode(), codes[0].encode(), b'"score"', record["model_sha256"].encode()):
        assert secret not in data and secret not in remote.read_bytes()
    with patch.object(ledger, "ROOT", root), patch.object(fixed, "ROOT", root):
        changed, state = ledger.close_record(remote.read_bytes(), key, "Smoke-1")
        assert changed and len(state["entries"]) == 1
        report = attempts.best(state)["report"]
        local = root / "results/reports/RPS-SMOKE-1.md"
        local.parent.mkdir(parents=True)
        local.write_bytes(render_report(report))
        assert read_report(local) == report
    assert report["hidden"]["status"] == "ok" and report["hidden"]["count"] == 18
    output = "".join(o.text for o in teacher.cells[-1].outputs if o.output_type == "stream")
    assert f'本次总分 {report["score"]["total"]:.2f}/100' in output
    assert f'个人阶段 {record["score"]["total"]:.2f}/75' in output
    assert f'教师测试 {report["score"]["hidden_points"]:.2f}/25' in output
    assert output.index("待收录") < output.index("已确认收录") < output.index("最高分")
    for field in ("model_sha256", "student_id", "mode", "design", "rows"):
        assert report[field] == record[field]
    run(root, "-m", "arena.grades")
    assert "Smoke-1" in (root / "results" / "grades.csv").read_text(encoding="utf-8-sig")
    print("两阶段 Notebook、一次码、模拟自动收取、教师复核、最终报告与成绩汇总均通过。")


def check_rejection(root, path, modified):
    original = path.read_bytes()
    try:
        path.write_bytes(modified)
        result = subprocess.run([sys.executable, "arena/play_rps.py", "--teacher"],
                                cwd=root, capture_output=True, text=True, timeout=60)
        assert result.returncode == 1 and "Traceback" not in result.stderr, result
        assert not list((root / "outbox").glob("*.md"))
    finally:
        path.write_bytes(original)


def smoke(tmp):
    src = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(src))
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

    shutil.copy(src / "teacher_test.ipynb", root / "teacher_test.ipynb")
    check_encrypted(root, tmp / "student" / "FinalRPS")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        smoke(Path(folder))
