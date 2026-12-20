"""采集台的本机存储。浏览器只传分类和图片，不传磁盘路径。"""
from base64 import b64decode, b64encode
from collections import Counter
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from threading import Lock


_DRAFTS = 'outbox/collect-drafts'
_SAVED = 'hidden'
_KEYS = tuple(group + '/' + label for group in ('normal', 'hard')
              for label in ('rock', 'paper', 'scissors'))
_NAME = re.compile(r'rps-[0-9]{13}-[0-9a-z]{1,7}-(?:00[1-9]|0[1-9][0-9]|100)\.(?:webp|png)')


def _image(name, data, draft):
    """浏览器负责完整解码。这里另查文件类型和画布尺寸，无需安装图像库。"""
    ext = Path(name).suffix.lower()
    size = None
    if (ext == '.png' and data.startswith(b'\x89PNG\r\n\x1a\n\0\0\0\rIHDR')
            and b'IDAT' in data and data.endswith(b'\0\0\0\0IEND\xaeB\x60\x82')):
        size = (int.from_bytes(data[16:20], 'big'), int.from_bytes(data[20:24], 'big'))
    elif (ext == '.webp' and len(data) >= 26 and data[:4] == b'RIFF'
          and data[8:12] == b'WEBP' and int.from_bytes(data[4:8], 'little') == len(data)-8):
        codec = data[12:16]
        if codec == b'VP8 ' and data[23:26] == b'\x9d\x01\x2a' and len(data) >= 30:
            size = tuple(int.from_bytes(data[i:i+2], 'little') & 0x3fff for i in (26, 28))
        elif codec == b'VP8L' and data[20] == 0x2f:
            dims = int.from_bytes(data[21:25], 'little')
            size = ((dims & 0x3fff)+1, ((dims >> 14) & 0x3fff)+1)
        elif codec == b'VP8X' and len(data) > 30 and not data[20] & 2:
            size = tuple(int.from_bytes(data[i:i+3], 'little')+1 for i in (24, 27))
    elif not draft and ext in ('.jpg', '.jpeg') and data.startswith(b'\xff\xd8\xff'):
        return
    if not size or 0 in size or (draft and size != (64, 64)):
        raise ValueError('图片格式有误或草稿尺寸不是 64×64，请检查 ' + name)


def _decode(items, removing=False):
    if not isinstance(items, list) or not items:
        raise ValueError('请选择要处理的草稿。')
    result = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {'key', 'name', 'data'}:
            raise ValueError('草稿字段错误。')
        key, name, encoded = item['key'], item['name'], item['data']
        if (key not in _KEYS or not isinstance(name, str) or not _NAME.fullmatch(name)
                or not isinstance(encoded, str) or (key, name) in result):
            raise ValueError('草稿分类或文件名无效，或有重复项目。')
        data = b64decode(encoded, validate=True)
        if not removing:
            _image(name, data, True)
        result[key, name] = data
    return result


def _merge(existing, incoming):
    for path in incoming.keys() & existing.keys():
        if existing[path] != incoming[path]:
            raise ValueError('同名文件内容不同，未覆盖 ' + path[1])
    merged = {**existing, **incoming}
    if len({(k, n.casefold()) for k, n in merged}) != len(merged):
        raise ValueError('存在仅大小写不同的重名文件，请检查。')
    counts = Counter(k for k, _ in merged)
    if any(n > 100 for n in counts.values()):
        raise ValueError('每组每种手势最多保存 100 张。')
    return merged


def _check_path(path, directory):
    info = path.lstat()
    regular = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    if not regular or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError('采集目录不能使用链接或特殊文件，请检查 ' + path.name)


class CollectionStore:
    def __init__(self, root):
        self.root = Path(root).absolute()
        _check_path(self.root, True)
        self._lock = Lock()

    def _folder(self, area, key, create=False):
        path = self.root
        for part in (area + '/' + key).split('/'):
            path = path / part
            if create:
                path.mkdir(exist_ok=True)
            try:
                _check_path(path, True)
            except FileNotFoundError:
                if create:
                    raise
                return None
        return path

    def _list(self, area):
        result = {}
        for key in _KEYS:
            folder = self._folder(area, key)
            if folder is None:
                continue
            for path in sorted(folder.iterdir()):
                if area == _DRAFTS:
                    if not _NAME.fullmatch(path.name):
                        continue
                elif path.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
                    continue
                _check_path(path, False)
                result[key, path.name] = path.read_bytes()
        return result

    def read(self):
        def encode(files):
            return [dict(key=k, name=n, data=b64encode(data).decode('ascii'))
                    for (k, n), data in files.items()]
        with self._lock:
            drafts, saved = self._list(_DRAFTS), self._list(_SAVED)
            # 中断后同一张照片可能在两个目录中，核对一致时只计一次。
            return dict(drafts=encode(drafts), saved=encode(
                {p: data for p, data in saved.items() if drafts.get(p) != data}))

    def _put(self, area, current, expected):
        for (key, name), data in expected.items():
            if (key, name) in current:
                continue
            folder = self._folder(area, key, create=True)
            # 先在同目录完整落盘，再原子追加。目标已存在时必须失败，不能替换。
            stream = NamedTemporaryFile(dir=folder, delete=False)
            temp = Path(stream.name)
            try:
                with stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                if os.name == 'nt':
                    os.rename(temp, folder / name)
                else:
                    os.link(temp, folder / name)
            finally:
                temp.unlink(missing_ok=True)
        if self._list(area) != expected:
            raise ValueError('写入后图片核对失败，草稿已保留。')

    def stage(self, items):
        incoming = _decode(items)
        with self._lock:
            current = self._list(_DRAFTS)
            expected = _merge(current, incoming)
            _merge(self._list(_SAVED), expected)
            self._put(_DRAFTS, current, expected)
        return len(incoming)

    def _remove(self, selected):
        for (key, name), data in selected.items():
            folder = self._folder(_DRAFTS, key)
            if folder is None:
                raise ValueError('草稿目录已变化，请刷新页面。')
            path = folder / name
            _check_path(path, False)
            if path.read_bytes() != data:
                raise ValueError('草稿已改变，未删除 ' + name)
            path.unlink()

    def remove(self, items):
        selected = _decode(items, removing=True)
        with self._lock:
            drafts = self._list(_DRAFTS)
            if any(drafts.get(p) != data for p, data in selected.items()):
                raise ValueError('草稿已变化，请刷新页面。')
            self._remove(selected)
        return len(selected)

    def publish(self, items):
        incoming = _decode(items)
        with self._lock:
            if self._list(_DRAFTS) != incoming:
                raise ValueError('草稿已变化，请刷新页面后再同步。')
            saved = self._list(_SAVED)
            expected = _merge(saved, incoming)
            counts = Counter(k for k, _ in expected)
            for group in ('normal', 'hard'):
                sizes = {counts[k] for k in _KEYS if k.startswith(group + '/')}
                if len(sizes) != 1 or 0 in sizes:
                    raise ValueError('两组各自的三种手势数量要相同，每类需 1–100 张。')
            for (_, name), data in saved.items():
                _image(name, data, False)
            self._put(_SAVED, saved, expected)
            self._remove(incoming)
        return len(incoming)
