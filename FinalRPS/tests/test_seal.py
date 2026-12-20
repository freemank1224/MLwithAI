"""只用临时生成的模拟数据检查加密发放和两种复核方式。"""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from arena import fixed, seal


class SealTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, value in (("ROOT", self.root), ("_verified_labels", None)):
            mock = patch.object(fixed, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        self.pin = self.root / "fixed.sha256"
        self.package = self.root / "fixed.enc"
        self.source = self.root / "fixed.npz"
        self.labels = [0, 1, 2, 2, 0, 1]

    def make_package(self):
        import numpy as np

        np.savez(self.source, frames=np.zeros((6, 64, 64, 3), dtype=np.uint8),
                 labels=np.array(self.labels, dtype=np.uint8), normal_count=3)
        self.digest = sha256(self.source.read_bytes()).hexdigest()
        self.pin.write_text(self.digest, encoding="ascii")
        output = StringIO()
        with redirect_stdout(output):
            seal.seal(self.root)
        password = (self.root / "private" / "teacher-password.txt").read_text().strip()
        self.assertTrue(password)
        self.assertNotIn(password, output.getvalue())
        self.assertNotIn(password.encode(), self.package.read_bytes())
        return password

    def test_public_check_needs_only_counts_and_version(self):
        digest = "a" * 64
        self.pin.write_text(digest, encoding="ascii")
        self.package.write_bytes(seal.HEADER.pack(seal.MAGIC, 3, 3, bytes(16)))
        result = fixed._summary(digest, self.labels, 3, "012000")
        with patch.dict(sys.modules, {"numpy": None, "cryptography": None}), \
                patch.object(fixed, "decrypt", side_effect=AssertionError("公开复核不应解密")):
            fixed.verify_fixed(result)
            for field, bad in (("sha256", "b" * 64), ("predictions", "01200"),
                               ("predictions", "01200X"), ("normal_correct", 4),
                               ("hard_correct", -1), ("hard_correct", True),
                               ("normal_count", 6), ("count", 9), ("correct", 5),
                               ("accuracy_pct", 100.0)):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    fixed.verify_fixed({**result, field: bad})
            self.package.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                fixed.verify_fixed(result)

    def test_teacher_and_unlocked_session_recount_predictions(self):
        password = self.make_package()
        result = fixed._summary(self.digest, self.labels, 3, "012000")
        # 总命中数和百分比按伪造的两组满分同步修改，只有逐张核对才能发现。
        forged = dict(result, hard_correct=3, correct=6, accuracy_pct=100.0)
        with patch("getpass.getpass", return_value=password) as prompt:
            fixed.verify_fixed(result)
            with self.assertRaises(ValueError):
                fixed.verify_fixed(forged)
            prompt.assert_not_called()
            self.source.unlink()
            digest, frames, labels, split = fixed.load_fixed()
            self.assertEqual((digest, len(frames), labels.tolist(), split),
                             (self.digest, 6, self.labels, 3))
            fixed.verify_fixed(result)
            with self.assertRaises(ValueError):
                fixed.verify_fixed(forged)
            prompt.assert_called_once()
        self.assertFalse(self.source.exists())

    def test_password_and_integrity_failures_do_not_write_plaintext(self):
        password = self.make_package()
        self.source.unlink()
        for value in ("", "wrong"):
            with patch("getpass.getpass", return_value=value), self.assertRaises(seal.PasswordError):
                fixed.load_fixed()
        with patch("getpass.getpass", side_effect=EOFError), self.assertRaises(seal.PasswordError):
            fixed.load_fixed()
        with patch("getpass.getpass", return_value=password):
            self.pin.write_text("b" * 64, encoding="ascii")
            with self.assertRaises(ValueError):
                fixed.load_fixed()
            self.pin.write_text(self.digest, encoding="ascii")
            data = bytearray(self.package.read_bytes())
            data[len(data) // 2] ^= 1
            self.package.write_bytes(data)
            with self.assertRaises(seal.PasswordError):
                fixed.load_fixed()
        self.assertIsNone(fixed._verified_labels)
        self.assertFalse(self.source.exists())
