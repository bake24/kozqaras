"""Локальная страница для первичной сортировки фото. Задача 1.3.

`kab sort` поднимает сервер на 127.0.0.1 и открывает страницу: фото крупно, категория,
тип съёмки, «тот же объект», исключение. Каждый выбор сразу пишется в ручные колонки
manifest.csv (MANUAL_FIELDS), остальные колонки не меняются.

Правила:
- Сервер слушает только этот компьютер. Фото никуда не отправляются, страница не грузит
  ничего из интернета.
- data/raw/ только читается. Уменьшенные копии для показа делаются в памяти и на диск
  не пишутся: в data/work/ пишет один модуль, privacy.py.
- Запись идёт через ManifestRow и storage.write_csv: неверное значение отклоняется.
- Группы пересчитывает аудит: после сортировки запустить `kab audit`.
"""

from __future__ import annotations

import io
import json
import secrets
import threading
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pillow_heif
from PIL import Image, ImageOps
from pydantic import ValidationError

from kab.audit import is_retired
from kab.paths import MANIFEST_CSV, RAW, is_inside
from kab.schemas import ManifestRow
from kab.storage import read_csv, write_csv

pillow_heif.register_heif_opener()

MANUAL_FIELDS = ("category", "capture", "same_object_as", "excluded", "exclude_reason")
SHOWN_FIELDS = ("image_id", "source_path", "photographer", "city", "group_id", *MANUAL_FIELDS)
PAGE = Path(__file__).with_name("sorting_page.html")
DEFAULT_PORT = 8765
_LOCAL_HOSTS = ("127.0.0.1", "localhost")
_write_lock = threading.Lock()


class SortingError(ValueError):
    """Изменение отклонено: текст ошибки показывается на странице."""


def update_row(manifest: Path, image_id: str, changes: dict[str, object]) -> ManifestRow:
    """Меняет ручные колонки одной строки манифеста и сохраняет файл."""
    unknown = sorted(set(changes) - set(MANUAL_FIELDS))
    if unknown:
        raise SortingError(f"Эти колонки руками не меняются: {', '.join(unknown)}")
    changes = {k: (None if v == "" else v) for k, v in changes.items()}
    if changes.get("excluded") is False:
        changes["exclude_reason"] = None

    with _write_lock:
        rows = read_csv(manifest, ManifestRow)
        by_id = {r.image_id: r for r in rows}
        if image_id not in by_id:
            raise SortingError(f"Фото {image_id} нет в манифесте")
        target = changes.get("same_object_as")
        if target is not None and target not in by_id:
            raise SortingError(f"Фото {target} нет в манифесте")
        try:
            updated = ManifestRow.model_validate({**by_id[image_id].model_dump(), **changes})
        except ValidationError as e:
            raise SortingError("; ".join(err["msg"] for err in e.errors())) from e
        write_csv(manifest, [updated if r.image_id == image_id else r for r in rows], ManifestRow)
    return updated


def sortable_rows(manifest: Path) -> list[dict[str, object]]:
    """Строки для страницы. Пропавшие и снятые с учёта не показываем."""
    return [
        r.model_dump(mode="json", include=set(SHOWN_FIELDS))
        for r in read_csv(manifest, ManifestRow)
        if not is_retired(r)
    ]


@lru_cache(maxsize=256)
def _preview(path: str, mtime_ns: int, max_side: int) -> bytes:
    with Image.open(path) as im:
        im.draft("RGB", (max_side, max_side))  # JPEG декодируется сразу уменьшенным
        small = ImageOps.exif_transpose(im).convert("RGB")
        small.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def preview_jpeg(path: Path, max_side: int = 1600) -> bytes:
    """Уменьшенная копия в памяти, повёрнутая как видит человек. HEIC тоже отдаётся как JPEG."""
    return _preview(str(path), path.stat().st_mtime_ns, max(64, min(max_side, 3000)))


class SortingServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        manifest: Path,
        raw_dir: Path,
        port: int,
        handler: type[BaseHTTPRequestHandler] | None = None,
    ) -> None:
        super().__init__(("127.0.0.1", port), handler or _Handler)  # разметка: свой обработчик
        self.manifest, self.raw_dir = manifest, raw_dir
        self.token = secrets.token_urlsafe(16)  # чужая вкладка браузера не сможет менять манифест

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"


class _Handler(BaseHTTPRequestHandler):
    server: SortingServer

    def log_message(self, format: str, *args: object) -> None:
        pass  # консоль не засоряем: по запросу на каждое фото

    def _send(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: object, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(body, "application/json; charset=utf-8", status)

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _is_local(self) -> bool:
        return self.headers.get("Host", "").rsplit(":", 1)[0] in _LOCAL_HOSTS

    def do_GET(self) -> None:
        if not self._is_local():
            return self._error(HTTPStatus.FORBIDDEN, "Только с этого компьютера")
        url = urlparse(self.path)
        if url.path == "/":
            page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", self.server.token)
            return self._send(page.encode("utf-8"), "text/html; charset=utf-8")
        if url.path == "/api/rows":
            return self._json(sortable_rows(self.server.manifest))
        if url.path.startswith("/img/"):
            return self._image(url.path.removeprefix("/img/"), parse_qs(url.query))
        self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы")

    def _image(self, image_id: str, query: dict[str, list[str]]) -> None:
        row = next(
            (r for r in read_csv(self.server.manifest, ManifestRow) if r.image_id == image_id),
            None,
        )
        path = self.server.raw_dir / row.source_path if row else None
        if path is None or not is_inside(path, self.server.raw_dir) or not path.is_file():
            return self._error(HTTPStatus.NOT_FOUND, f"Нет файла для {image_id}")
        width = query.get("w", ["1600"])[0]
        self._send(preview_jpeg(path, int(width) if width.isdigit() else 1600), "image/jpeg")

    def do_POST(self) -> None:
        if not self._is_local() or self.headers.get("X-Kab-Token") != self.server.token:
            return self._error(HTTPStatus.FORBIDDEN, "Страница устарела: обнови её (F5)")
        if urlparse(self.path).path != "/api/row":
            return self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы")
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            image_id, changes = payload["image_id"], payload["changes"]
            row = update_row(self.server.manifest, image_id, changes)
        except SortingError as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._error(HTTPStatus.BAD_REQUEST, "Непонятный запрос")
        except OSError:
            return self._error(
                HTTPStatus.CONFLICT,
                "Не удалось записать manifest.csv. Если он открыт в Excel, закрой его.",
            )
        self._json(row.model_dump(mode="json", include=set(SHOWN_FIELDS)))


def make_server(
    manifest: Path = MANIFEST_CSV, raw_dir: Path = RAW, port: int = DEFAULT_PORT
) -> SortingServer:
    """Сервер сортировки на 127.0.0.1. port=0 = любой свободный порт."""
    return SortingServer(manifest, raw_dir, port)
