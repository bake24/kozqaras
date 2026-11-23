"""Локальная страница ручной проверки размытия. Задача 1.6.

`kab privacy-review` поднимает сервер на 127.0.0.1 и показывает каждое фото из data/work/
(то, что уйдёт моделям и в публикацию) с рамками детектора. Человек:
- щёлкает по рамке детектора, если это не лицо и не номер (рамка перестаёт размываться);
- обводит мышью пропущенное лицо или номер (ручная рамка; щелчок по ней удаляет);
- отмечает фото «проверено» или исключает его (причина пишется в manifest.csv).

Каждое изменение сразу пишется в privacy.jsonl, а файл в data/work/ перерисовывается.
Сервер слушает только этот компьютер; страница ничего не грузит из интернета.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from collections.abc import Sequence
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from kab import paths, privacy
from kab.schemas import Annotation, BoxKind, ManifestRow, PrivacyBox, PrivacyRow
from kab.sorting import SortingServer, preview_jpeg, update_row
from kab.sorting import _Handler as _BaseHandler
from kab.storage import read_csv, read_jsonl

PAGE = Path(__file__).with_name("privacy_page.html")
DEFAULT_PORT = 8767
EXCLUDE_PREFIX = "приватность: "
_lock = threading.Lock()


class ReviewError(ValueError):
    """Изменение отклонено: текст показывается на странице."""


def apply_review(
    image_id: str,
    *,
    blur_off: Sequence[int],
    manual: Sequence[Sequence[int]],
    reviewed: bool,
    privacy_path: Path = paths.PRIVACY_JSONL,
    manifest: Path = paths.MANIFEST_CSV,
    raw_dir: Path = paths.RAW,
    work_dir: Path = paths.WORK,
) -> PrivacyRow:
    """Новые решения человека по одному фото. Координаты рамок детектора не меняются."""
    with _lock:
        rows = privacy.load_rows(privacy_path)
        row = rows.get(image_id)
        if row is None:
            raise ReviewError(f"Фото {image_id} нет в privacy.jsonl: сначала kab privacy")
        auto = [b for b in row.boxes if b.kind is not BoxKind.MANUAL]
        off = set(blur_off)
        if not off <= set(range(len(auto))):
            raise ReviewError("Неизвестный номер рамки детектора")
        try:
            new_manual = [
                PrivacyBox(kind=BoxKind.MANUAL, x1=x1, y1=y1, x2=x2, y2=y2)
                for x1, y1, x2, y2 in manual
            ]
            updated = PrivacyRow.model_validate(
                {
                    **row.model_dump(),
                    "boxes": [
                        b.model_copy(update={"blur": i not in off}) for i, b in enumerate(auto)
                    ]
                    + new_manual,
                    "reviewed": bool(reviewed),
                }
            )
        except (ValidationError, ValueError, TypeError) as e:
            raise ReviewError(f"Неверная рамка: {e}") from e
        if updated.render_key != privacy.render_key(updated.raw_sha256, updated.boxes):
            m = next(r for r in read_csv(manifest, ManifestRow) if r.image_id == image_id)
            updated = privacy.render(updated, raw_dir / m.source_path, work_dir)
        rows[image_id] = updated
        privacy.save_rows(privacy_path, rows)
    return updated


def exclude_photo(
    image_id: str,
    reason: str,
    *,
    manifest: Path = paths.MANIFEST_CSV,
    work_dir: Path = paths.WORK,
) -> None:
    """Исключает фото из датасета (manifest.csv) и убирает его копию из data/work/."""
    reason = reason.strip()
    if not reason:
        raise ReviewError("Нужна причина исключения")
    with _lock:
        update_row(
            manifest, image_id, {"excluded": True, "exclude_reason": EXCLUDE_PREFIX + reason}
        )
        paths.ensure_writable(paths.work_image(image_id, work_dir)).unlink(missing_ok=True)


def review_state(
    privacy_path: Path, manifest: Path, annotations_path: Path
) -> list[dict[str, object]]:
    """Фото в работе с рамками и ответами разметки (чтобы размытие не закрыло ответ)."""
    rows = privacy.load_rows(privacy_path)
    answers: dict[str, list[dict[str, object]]] = defaultdict(list)
    if Path(annotations_path).is_file():
        for a in read_jsonl(annotations_path, Annotation):
            answers[a.image_id].append({"template_id": a.template_id, "answers": list(a.answers)})
    out = []
    for m in privacy.active_rows(manifest):
        r = rows.get(m.image_id)
        if r is None:
            continue
        out.append(
            {
                "image_id": m.image_id,
                "category": m.category.value if m.category else None,
                "width": r.width,
                "height": r.height,
                "reviewed": r.reviewed,
                "boxes": [b.model_dump(mode="json") for b in r.boxes],
                "annotations": answers.get(m.image_id, []),
            }
        )
    return out


class PrivacyServer(SortingServer):
    def __init__(
        self,
        manifest: Path,
        raw_dir: Path,
        work_dir: Path,
        privacy_path: Path,
        annotations_path: Path,
        port: int,
    ) -> None:
        super().__init__(manifest, raw_dir, port, _Handler)
        self.work_dir, self.privacy_path, self.annotations_path = (
            work_dir,
            privacy_path,
            annotations_path,
        )


class _Handler(_BaseHandler):
    server: PrivacyServer  # type: ignore[assignment]

    def do_GET(self) -> None:
        if not self._is_local():
            return self._error(HTTPStatus.FORBIDDEN, "Только с этого компьютера")
        url = urlparse(self.path)
        s = self.server
        if url.path == "/":
            page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", s.token)
            return self._send(page.encode("utf-8"), "text/html; charset=utf-8")
        if url.path == "/api/state":
            return self._json(review_state(s.privacy_path, s.manifest, s.annotations_path))
        width = parse_qs(url.query).get("w", ["1600"])[0]
        size = int(width) if width.isdigit() else 1600
        if url.path.startswith("/work/"):
            path = paths.work_image(url.path.removeprefix("/work/"), s.work_dir)
            if not paths.is_inside(path, s.work_dir) or not path.is_file():
                return self._error(HTTPStatus.NOT_FOUND, "Нет файла в data/work/")
            return self._send(preview_jpeg(path, size), "image/jpeg")
        if url.path.startswith("/img/"):  # оригинал: посмотреть, что под размытием
            return self._image(url.path.removeprefix("/img/"), {"w": [str(size)]})
        self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы")

    def do_POST(self) -> None:
        if not self._is_local() or self.headers.get("X-Kab-Token") != self.server.token:
            return self._error(HTTPStatus.FORBIDDEN, "Страница устарела: обнови её (F5)")
        s = self.server
        route = urlparse(self.path).path
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            image_id = str(payload["image_id"])
            if route == "/api/row":
                row = apply_review(
                    image_id,
                    blur_off=[int(i) for i in payload.get("blur_off", [])],
                    manual=[[int(v) for v in b] for b in payload.get("manual", [])],
                    reviewed=bool(payload.get("reviewed", False)),
                    privacy_path=s.privacy_path,
                    manifest=s.manifest,
                    raw_dir=s.raw_dir,
                    work_dir=s.work_dir,
                )
                return self._json(
                    {
                        "reviewed": row.reviewed,
                        "boxes": [b.model_dump(mode="json") for b in row.boxes],
                    }
                )
            if route == "/api/exclude":
                exclude_photo(
                    image_id,
                    str(payload.get("reason", "")),
                    manifest=s.manifest,
                    work_dir=s.work_dir,
                )
                return self._json({"excluded": True})
        except ReviewError as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._error(HTTPStatus.BAD_REQUEST, "Непонятный запрос")
        except OSError:
            return self._error(
                HTTPStatus.CONFLICT,
                "Не удалось записать файл. Если manifest.csv открыт в Excel, закрой его.",
            )
        self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы")


def make_server(
    manifest: Path = paths.MANIFEST_CSV,
    raw_dir: Path = paths.RAW,
    work_dir: Path = paths.WORK,
    privacy_path: Path = paths.PRIVACY_JSONL,
    annotations_path: Path = paths.ANNOTATIONS_JSONL,
    port: int = DEFAULT_PORT,
) -> PrivacyServer:
    """Сервер проверки на 127.0.0.1. port=0 = любой свободный порт."""
    return PrivacyServer(manifest, raw_dir, work_dir, privacy_path, annotations_path, port)
