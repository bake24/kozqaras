"""Чтение и запись JSONL/JSON/CSV. Все записи проходят через ensure_writable().

Запись атомарная (временный файл + os.replace), чтобы оборванный прогон
не оставил наполовину записанный манифест.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from kab.paths import ensure_writable

T = TypeVar("T", bound=BaseModel)


class JsonlFormatError(ValueError):
    def __init__(self, path: Path, line_no: int, cause: Exception) -> None:
        super().__init__(f"{path}:{line_no}: {cause}")
        self.path, self.line_no, self.cause = path, line_no, cause


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def iter_jsonl_raw(path: Path) -> Iterator[tuple[int, dict]]:
    """(номер строки, объект). Пустые строки пропускаются."""
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as e:
                raise JsonlFormatError(Path(path), line_no, e) from e


def read_jsonl(path: Path, model: type[T]) -> list[T]:
    """Читает и валидирует весь файл. Ошибка указывает номер строки."""
    out: list[T] = []
    for line_no, obj in iter_jsonl_raw(path):
        try:
            out.append(model.model_validate(obj))
        except ValidationError as e:
            raise JsonlFormatError(Path(path), line_no, e) from e
    return out


def scan_jsonl(path: Path, model: type[T]) -> Iterator[tuple[int, T | Exception]]:
    """(номер строки, запись или её ошибка). Для валидаторов: битая строка не прерывает чтение."""
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, model.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as e:
                yield line_no, e


def append_jsonl(path: Path, records: Iterable[BaseModel]) -> int:
    """Дописывает записи в конец файла и сбрасывает на диск. Возвращает число строк."""
    path = ensure_writable(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")
            n += 1
        f.flush()
        os.fsync(f.fileno())
    return n


def write_text_atomic(path: Path, text: str, encoding: str = "utf-8") -> None:
    path = ensure_writable(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, obj: BaseModel | dict | list) -> None:
    if isinstance(obj, BaseModel):
        text = obj.model_dump_json(indent=2)
    else:
        text = json.dumps(obj, ensure_ascii=False, indent=2, default=str)
    write_text_atomic(path, text + "\n")


# ---------------------------------------------------------------- CSV
# Пустая ячейка = None, булевы = true/false, даты в ISO 8601, списки через « | ».
# CSV пишется с BOM (utf-8-sig), чтобы Excel на Windows открывал кириллицу.


def _csv_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, tuple | list):
        return " | ".join(_csv_cell(v) for v in value)
    return str(value)


def write_csv(path: Path, rows: Sequence[BaseModel], model: type[BaseModel]) -> None:
    fields = list(model.model_fields)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({f: _csv_cell(getattr(row, f)) for f in fields})
    write_text_atomic(path, buf.getvalue(), encoding="utf-8-sig")


def read_csv(path: Path, model: type[T]) -> list[T]:
    """Читает и валидирует CSV. Ошибка указывает номер строки файла."""
    out: list[T] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for line_no, raw in enumerate(csv.DictReader(f), start=2):
            obj = {k: (v if v != "" else None) for k, v in raw.items()}
            try:
                out.append(model.model_validate(obj))
            except ValidationError as e:
                raise JsonlFormatError(Path(path), line_no, e) from e
    return out
