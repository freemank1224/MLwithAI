"""教师从本机 fixed.npz 制作加密包。密码不写入源码、命令行或输出。"""
import base64
import getpass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import secrets
from struct import Struct

from .protocol import ROOT

MAGIC = b"RPS2"
HEADER = Struct(">4sHH16s")
MAX_PLAIN = 8 * 1024 * 1024


class PasswordError(RuntimeError):
    """输错密码时中止本次测试，保留已有个人记录和上次正式报告。"""


def _cipher(password, salt):
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    kdf = Argon2id(salt=salt, length=32, iterations=3, lanes=4, memory_cost=65536)
    return Fernet(base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8"))))


def counts(header):
    """仅公开普通组与困难组的张数，供收取报告时核对。"""
    if len(header) != HEADER.size:
        raise ValueError("测试包头不完整。")
    magic, normal, hard, _ = HEADER.unpack(header)
    if magic != MAGIC or not all(0 < n <= 300 and n % 3 == 0 for n in (normal, hard)):
        raise ValueError("测试包分组无效。")
    return normal, hard


def decrypt(package, password=None):
    from cryptography.fernet import InvalidToken

    counts(package[:HEADER.size])
    if len(package) < 120:
        raise ValueError("加密包格式无效。")
    if password is None:
        try:
            password = getpass.getpass("请输入向老师领取的教师测试密码（输入时隐藏） ").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise PasswordError("已取消教师测试，个人成绩已保留。") from exc
    if not password:
        raise PasswordError("未输入密码。请向老师领取密码，再运行教师测试。")
    try:
        return _cipher(password, package[8:HEADER.size]).decrypt(package[HEADER.size:])
    except InvalidToken:
        raise PasswordError("密码错误或加密包已损坏。个人成绩已保留，请核对后重试。") from None


def seal(root: Path):
    import numpy as np
    source, pin = root / "fixed.npz", root / "fixed.sha256"
    package = root / "fixed.enc"
    private = root / "private"
    password_file = private / "teacher-password.txt"
    if private.is_symlink() or source.is_symlink() or pin.is_symlink():
        raise ValueError("不能使用链接作为测试文件或教师密码目录。")
    if package.exists() or password_file.exists() or package.is_symlink() or password_file.is_symlink():
        raise ValueError("加密包或教师密码已存在。换题时请先将旧版本一起备份到仓库外。")
    with source.open("rb") as stream:
        data = stream.read(MAX_PLAIN + 1)
    if not data or len(data) > MAX_PLAIN or sha256(data).hexdigest() != pin.read_text(encoding="ascii").strip():
        raise ValueError("原始包校验失败，未加密。")
    password = secrets.token_urlsafe(18)
    salt = secrets.token_bytes(16)
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        normal = int(archive["normal_count"].item())
        header = HEADER.pack(MAGIC, normal, archive["labels"].size - normal, salt)
    counts(header)
    cipher = _cipher(password, salt)
    token = cipher.encrypt(data)
    if cipher.decrypt(token) != data:
        raise ValueError("加密后的内容校验失败。")
    private.mkdir(mode=0o700, exist_ok=True)
    with os.fdopen(os.open(password_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write((password + "\n").encode("ascii"))
    with package.open("xb") as stream:
        stream.write(header + token)
    print("已生成", package, "。仅发布 fixed.enc 和 fixed.sha256。")
    print("教师密码请单独保管，位置为", password_file)


if __name__ == "__main__":
    try:
        seal(ROOT)
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(str(error))
