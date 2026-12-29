"""按字节偏移随机读取 JSONL，数据和行索引均使用只读内存映射。"""

import json
import mmap
import operator
import os
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock


_HEADER = struct.Struct("<8sQQqQ")  # 格式版本、文件标识、字节数、修改时间、样本数
_OFFSET = struct.Struct("<Q")


def _signature(stat):
    return b"VLMIDX01", stat.st_ino, stat.st_size, stat.st_mtime_ns


def _cached_count(index, signature):
    try:
        with index.open("rb") as f:
            header = f.read(_HEADER.size)
            size = os.fstat(f.fileno()).st_size
    except FileNotFoundError:
        return None
    if len(header) == _HEADER.size:
        fields = _HEADER.unpack(header)
        count = fields[-1]
        if count and fields[:-1] == signature and size == _HEADER.size + count * _OFFSET.size:
            return count
    return None


def _build_index(path, index, signature):
    # 一次只扫描一行。先写临时文件，防止其他进程读到未完成的索引。
    with TemporaryDirectory(dir=index.parent) as tmp:
        pending = Path(tmp) / index.name
        with path.open("rb") as src, pending.open("wb") as dst:
            dst.write(_HEADER.pack(*signature, 0))
            offset = count = 0
            for line in src:
                # 两种数据集都要求每行是对象，跳过空行和明显截断的记录。
                if line.lstrip().startswith(b"{") and line.rstrip().endswith(b"}"):
                    dst.write(_OFFSET.pack(offset))
                    count += 1
                offset += len(line)
            dst.seek(0)
            dst.write(_HEADER.pack(*signature, count))
        if _signature(path.stat()) != signature:
            raise RuntimeError(f"构建索引时数据文件发生变化，请重新加载 {path}")
        if not count:
            raise ValueError(f"{path} 里没有可用样本")
        pending.replace(index)
    return count


def _mmap_readonly(path):
    with path.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)


class MMapJsonl:
    """首次扫描后缓存每条样本的 64 位起始偏移，取样时仅解析目标行。"""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.index = self.path.with_name(self.path.name + ".idx")
        self.signature = _signature(self.path.stat())
        self._data = self._offsets = None
        count = _cached_count(self.index, self.signature)
        if count is None:
            # 多个训练进程同时启动时只允许一个进程建索引。
            with FileLock(str(self.index) + ".lock"):
                count = _cached_count(self.index, self.signature)
                if count is None:
                    count = _build_index(self.path, self.index, self.signature)
        self._count = count

    def __len__(self):
        return self._count

    def __getstate__(self):
        # spawn worker 只接收路径和元数据，在首次取样时自行打开映射。
        return {**self.__dict__, "_data": None, "_offsets": None}

    def close(self):
        if self._data is not None:
            self._data.close()
            self._offsets.close()
            self._data = self._offsets = None

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError(index)
        if self._data is None:
            if _signature(self.path.stat()) != self.signature:
                raise RuntimeError(f"数据文件发生变化，请重新加载 {self.path}")
            self._offsets = _mmap_readonly(self.index)
            self._data = _mmap_readonly(self.path)

        # 只按位置读取，不使用 seek/readline 的共享游标，fork 后也可并发读取。
        pos = _HEADER.size + index * _OFFSET.size
        start, = _OFFSET.unpack_from(self._offsets, pos)
        end = self._data.find(b"\n", start)
        if end < 0:  # 末行可以没有换行符
            end = len(self._data)
        try:
            return json.loads(self._data[start:end])
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"{self.path} 字节偏移 {start} 处的 JSON 无效") from exc
