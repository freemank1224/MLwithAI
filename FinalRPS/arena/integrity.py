"""核对课程公共代码，不运行学生的 Notebook。清单由教师随代码发布。"""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


MODULES = ("training", "play_rps", "fixed", "model", "live", "protocol", "design", "report", "integrity", "seal",
           "attempts", "ledger", "registry", "submit", "upload")
LOCKED_CELLS = ("inputs", "fit", "inspect", "export", "personal")
MANIFEST = "arena/course_files.json"


def _read(root, name):
    path = root / name
    try:
        if not path.is_symlink() and path.is_file():
            return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        pass
    raise ValueError(f"无法读取课程文件 {name}，请恢复课程仓库中的原文件。")


def _json(root, name):
    try:
        return json.loads(_read(root, name))
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"{name} 格式无效，请检查文件是否保存完整。") from exc


def _digest(source):
    text = source.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    return sha256(text.encode("utf-8")).hexdigest()


def _snapshot(root):
    notebook = _json(root, "train.ipynb")
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("train.ipynb 缺少单元格。")
    result = {}
    for name in (*LOCKED_CELLS, "student-cnn"):
        cells = [c for c in notebook["cells"] if isinstance(c, dict) and c.get("id") == name]
        if len(cells) != 1 or cells[0].get("cell_type") != "code":
            raise ValueError(f"train.ipynb 必须包含且仅包含一个 {name} 代码单元格。")
        source = cells[0].get("source")
        if isinstance(source, list) and all(isinstance(s, str) for s in source):
            source = "".join(source)
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"train.ipynb 的 {name} 单元格缺少代码。")
        if name == "student-cnn":
            try:
                body = ast.parse(source).body
            except (SyntaxError, RecursionError, ValueError) as exc:
                raise ValueError("请检查 student-cnn 单元格的 Python 语法。") from exc
            if not any(isinstance(node, ast.FunctionDef) and node.name == "build_cnn" for node in body):
                raise ValueError("请在 student-cnn 单元格中定义 build_cnn 函数。")
        else:
            result[f"train.ipynb#{name}"] = _digest(source)
    for module in MODULES:
        name = f"arena/{module}.py"
        result[name] = _digest(_read(root, name))
    return result


def verify_course(root: Path) -> None:
    """报告课程版本不一致或误改。清单和程序均在学生本机，不能证明代码确实执行过。"""
    expected = _json(root, MANIFEST)
    actual = _snapshot(root)
    if not isinstance(expected, dict) or expected.keys() != actual.keys():
        raise ValueError("课程代码清单版本不一致，请同步课程仓库。")
    changed = [key for key, value in actual.items() if expected[key] != value]
    if changed:
        raise ValueError("课程公共代码与发布版本不符，请保留自己的 CNN 并恢复 " + "、".join(changed))


def update_manifest(root: Path) -> None:
    text = json.dumps(_snapshot(root), indent=2, sort_keys=True)
    target = root / MANIFEST
    if target.is_symlink():
        raise ValueError("课程代码清单不能是符号链接。")
    target.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="仅教师更新课程源码后重新生成清单")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.update:
            update_manifest(root)
            print("已更新", MANIFEST)
        verify_course(root)
        print("课程公共代码检查通过。")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
