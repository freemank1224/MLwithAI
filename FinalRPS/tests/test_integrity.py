"""仅用临时课程副本检查源码清单，无需安装训练环境。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from arena import integrity


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "arena").mkdir()
        for module in integrity.MODULES:
            (self.root / f"arena/{module}.py").write_bytes(b"one()\ntwo()\n")
        self.cells = [{"id": key, "cell_type": "code", "source": ["one()\n", "two()"]}
                      for key in integrity.LOCKED_CELLS]
        self.cells.append({"id": "student-cnn", "cell_type": "code",
                           "source": "def build_cnn(): return CNN()"})
        self.save()
        integrity.update_manifest(self.root)

    def save(self):
        (self.root / "train.ipynb").write_text(json.dumps({"cells": self.cells}), encoding="utf-8")

    def test_student_cnn_not_executed_or_pinned_and_notebook_noise_ignored(self):
        self.cells[-1]["source"] = "raise RuntimeError()\ndef build_cnn():\n    return CustomNet()"
        self.cells[0].update(source="one()\r\ntwo()\r\n", outputs=[{}], execution_count=2,
                             metadata={"editable": True})
        self.cells.append({"id": "identity", "cell_type": "code", "source": "STUDENT_ID = 'S1'"})
        self.save()
        (self.root / "arena/training.py").write_bytes(b"one()\r\ntwo()\r\n")
        integrity.verify_course(self.root)

    def test_public_code_cannot_be_replaced_or_dropped(self):
        for cell in self.cells[:-1]:
            for changes in ({"source": "modified()"}, {"id": "unknown"}, {"cell_type": "markdown"}):
                key = cell["id"]
                with self.subTest(key=key, changes=changes), patch.dict(cell, changes):
                    self.save()
                    with self.assertRaisesRegex(ValueError, key):
                        integrity.verify_course(self.root)
        self.cells.append(self.cells[0])
        self.save()
        with self.assertRaisesRegex(ValueError, "inputs"):
            integrity.verify_course(self.root)

    def test_cnn_definition_required(self):
        for source in ("", "# def build_cnn(): pass", "def build_cnn(", "class CNN: pass"):
            self.cells[-1]["source"] = source
            self.save()
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "student-cnn"):
                integrity.verify_course(self.root)

    def test_modules_and_manifest_fail_closed(self):
        path = self.root / "arena/play_rps.py"
        path.write_bytes(b"pass")
        with self.assertRaisesRegex(ValueError, "play_rps.py"):
            integrity.verify_course(self.root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "play_rps.py"):
            integrity.verify_course(self.root)
        path.write_bytes(b"one()\ntwo()")
        manifest = self.root / integrity.MANIFEST
        manifest.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "清单"):
            integrity.verify_course(self.root)
        manifest.unlink()
        with self.assertRaisesRegex(ValueError, "course_files.json"):
            integrity.verify_course(self.root)
        self.assertFalse(manifest.exists())
