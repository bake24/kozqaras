"""Приватность. Задача 1.6.

data/raw/ -> data/work/<image_id>.jpg: кадр повёрнут как видит человек, переведён в sRGB,
лица и автономера размыты, метаданных нет совсем (ни EXIF с GPS, ни XMP, ни ICC).
Модели в бенчмарке (runner.py) и публикация получают только эти файлы.

Детекторы (веса в data/models/, скачиваются один раз, sha256 сверяется):
- лица: YuNet 2023mar из OpenCV Zoo (MIT). Видит лица 10–300 px, поэтому кадр
  прогоняется в трёх масштабах (FACE_SCALES), рамки сводятся NMS;
- номера: YOLOv9-s 608 из open-image-models (onnxruntime, без torch). Маленькие
  номера на 24 Мп теряются при сжатии до 608, поэтому ещё четыре перекрывающихся
  четверти кадра.

Детектор пропускает: лица в профиль, затылки, номера под углом. Поэтому каждое фото
человек смотрит на странице `kab privacy-review` (privacy_review.py): снимает ложные
рамки, дорисовывает пропущенные, отмечает «проверено» или исключает фото. Рамки
и отметки живут в data/manifests/privacy.jsonl, исключение — в manifest.csv.

Идемпотентность: детектор запускается заново, только если сменился оригинал или
DETECTOR_VERSION; файл в data/work/ пишется заново, только если сменились рамки,
RENDER_VERSION или файл пропал/изменился. Перезапуск без изменений ничего не пишет.

Готово, когда: в data/work/ нет ни одного фото с метаданными (check_work),
есть список исключённых с причиной (summary).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import tempfile
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

import numpy as np
import pillow_heif
from PIL import Image, ImageCms, ImageOps

from kab import paths
from kab.audit import is_retired
from kab.schemas import BoxKind, ManifestRow, PrivacyBox, PrivacyRow
from kab.storage import read_csv, read_jsonl, sha256_file, write_text_atomic

pillow_heif.register_heif_opener()

LOCAL_TZ = ZoneInfo("Asia/Almaty")

FACE_SCORE = 0.5
FACE_SCALES = (640, 1600, 3200)  # длинная сторона кадра для каждого прохода YuNet
PLATE_SCORE = 0.25
PLATE_TILE = 0.6  # доля стороны кадра у каждой из четырёх четвертей
NMS_IOU = 0.3
DETECTOR_VERSION = "yunet2023mar@0.5x640,1600,3200+yolov9s608@0.25+tiles0.6"

PAD = {BoxKind.FACE: 0.25, BoxKind.PLATE: 0.10, BoxKind.MANUAL: 0.0}  # запас вокруг рамки
JPEG_QUALITY = 92
RENDER_VERSION = "r1:srgb,pixelate8+gauss,q92"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str


FACE_MODEL = ModelFile(
    "face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)
PLATE_MODEL = ModelFile(
    "yolo-v9-s-608-license-plates-end2end.onnx",
    "https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-s-608-license-plates-end2end.onnx",
    "2b878b38d9aa07b6ddc3ea75c4ffcb39869bc5c218e0a14002f60ab2f7b0be9a",
)


class PrivacyError(RuntimeError):
    """Обработка невозможна: не та модель, не тот размер кадра, метаданные в выходе."""


# ---------------------------------------------------------------- модели


def ensure_model(model: ModelFile, models_dir: Path = paths.MODELS_DIR) -> Path:
    """Путь к весам; при первом вызове скачивает. Неверный sha256 = ошибка, файл не берём."""
    path = models_dir / model.name
    if path.is_file() and sha256_file(path) == model.sha256:
        return path
    models_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=models_dir, suffix=".part")
    os.close(fd)
    try:
        urllib.request.urlretrieve(model.url, tmp)
        got = sha256_file(Path(tmp))
        if got != model.sha256:
            raise PrivacyError(f"{model.name}: sha256 {got}, ожидался {model.sha256}")
        Path(tmp).replace(path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


class Detector(Protocol):
    version: str

    def detect(self, rgb: np.ndarray) -> list[PrivacyBox]: ...


def _nms(found: list[tuple[float, float, float, float, float]]) -> list[tuple[int, ...]]:
    """(x1, y1, x2, y2, score) -> те же рамки без дублей из разных масштабов и кусков."""
    import cv2

    if not found:
        return []
    rects = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2, _ in found]
    keep = cv2.dnn.NMSBoxes(rects, [f[4] for f in found], 0.0, NMS_IOU)
    return [found[int(i)] for i in np.array(keep).reshape(-1)]


def _clip(
    found: Iterable[tuple[float, ...]], kind: BoxKind, width: int, height: int
) -> list[PrivacyBox]:
    out = []
    for x1, y1, x2, y2, score in found:
        bx1, by1 = max(0, int(x1)), max(0, int(y1))
        bx2, by2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        if bx2 > bx1 and by2 > by1:
            out.append(PrivacyBox(kind=kind, x1=bx1, y1=by1, x2=bx2, y2=by2, score=round(score, 3)))
    return out


class OnnxDetector:
    """YuNet (лица) + YOLOv9 (номера), всё на CPU."""

    version = DETECTOR_VERSION

    def __init__(self, models_dir: Path = paths.MODELS_DIR) -> None:
        import cv2
        from open_image_models import create_detector

        self._face = cv2.FaceDetectorYN.create(
            str(ensure_model(FACE_MODEL, models_dir)), "", (320, 320), FACE_SCORE, NMS_IOU, 5000
        )
        self._plate = create_detector(
            ensure_model(PLATE_MODEL, models_dir),
            backend="yolo_v9",
            class_labels=("License Plate",),
            conf_thresh=PLATE_SCORE,
            providers=["CPUExecutionProvider"],
        )

    def detect(self, rgb: np.ndarray) -> list[PrivacyBox]:
        import cv2

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        faces: list[tuple[float, float, float, float, float]] = []
        for long_side in FACE_SCALES:
            s = min(1.0, long_side / max(h, w))
            small = (
                bgr
                if s == 1.0
                else cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            )
            self._face.setInputSize((small.shape[1], small.shape[0]))
            _, rows = self._face.detect(small)
            for r in rows if rows is not None else []:
                x, y, bw, bh = (float(v) / s for v in r[:4])
                faces.append((x, y, x + bw, y + bh, float(r[-1])))

        plates: list[tuple[float, float, float, float, float]] = []
        tw, th = int(w * PLATE_TILE), int(h * PLATE_TILE)
        tiles = [(0, 0, w, h)] + [
            (x0, y0, x0 + tw, y0 + th) for x0 in (0, w - tw) for y0 in (0, h - th)
        ]
        for x0, y0, x1, y1 in tiles:
            crop = np.ascontiguousarray(bgr[y0:y1, x0:x1])
            for d in self._plate.predict(crop):
                b = d.bounding_box
                plates.append((b.x1 + x0, b.y1 + y0, b.x2 + x0, b.y2 + y0, float(d.confidence)))

        return _clip(_nms(faces), BoxKind.FACE, w, h) + _clip(_nms(plates), BoxKind.PLATE, w, h)


# ---------------------------------------------------------------- кадр


_SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def load_oriented(path: Path) -> np.ndarray:
    """Кадр как видит человек, в sRGB, без метаданных: массив H×W×3 uint8."""
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if icc:
        with contextlib.suppress(ImageCms.PyCMSError):  # битый профиль: оставляем как есть
            rgb = ImageCms.profileToProfile(
                rgb,
                ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                _SRGB,
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                outputMode="RGB",
            )
    return np.array(rgb)


def blur_regions(rgb: np.ndarray, boxes: Sequence[PrivacyBox]) -> np.ndarray:
    """Пикселизация и размытие поверх: по результату лицо и номер не восстановить."""
    import cv2

    out = rgb.copy()
    h, w = out.shape[:2]
    for b in boxes:
        if not b.blur:
            continue
        pad = PAD[b.kind]
        px, py = int((b.x2 - b.x1) * pad), int((b.y2 - b.y1) * pad)
        x1, y1 = max(0, b.x1 - px), max(0, b.y1 - py)
        x2, y2 = min(w, b.x2 + px), min(h, b.y2 + py)
        rw, rh = x2 - x1, y2 - y1
        block = max(4, max(rw, rh) // 8)
        small = cv2.resize(
            out[y1:y2, x1:x2],
            (max(1, rw // block), max(1, rh // block)),
            interpolation=cv2.INTER_AREA,
        )
        pix = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        k = (block * 2) | 1
        out[y1:y2, x1:x2] = cv2.GaussianBlur(pix, (k, k), 0)
    return out


def save_clean_jpeg(rgb: np.ndarray, path: Path) -> str:
    """Пишет JPEG без единого блока метаданных, атомарно. Возвращает sha256 файла."""
    path = paths.ensure_writable(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True)
    data = buf.getvalue()
    problems = metadata_problems_bytes(data)
    if problems:
        raise PrivacyError(f"{path.name}: {'; '.join(problems)}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return hashlib.sha256(data).hexdigest()


def metadata_problems_bytes(data: bytes) -> list[str]:
    """Что в JPEG кроме картинки: любой APPn, кроме APP0 (JFIF), и комментарии."""
    if data[:2] != b"\xff\xd8":
        return ["не JPEG"]
    problems: list[str] = []
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return [*problems, "битая структура JPEG"]
        marker = data[i + 1]
        if marker == 0xFF:  # заполнитель
            i += 1
            continue
        if marker == 0xDA:  # начало сжатых данных: метаданных дальше нет
            break
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        payload = data[i + 4 : i + 2 + length]
        if 0xE1 <= marker <= 0xEF:
            tag = payload[:12].split(b"\x00")[0].decode("latin-1", "replace") or "?"
            problems.append(f"APP{marker - 0xE0} ({tag})")
        elif marker == 0xFE:
            problems.append("комментарий COM")
        i += 2 + length
    return problems


def metadata_problems(path: Path) -> list[str]:
    return metadata_problems_bytes(Path(path).read_bytes())


def render_key(raw_sha256: str, boxes: Sequence[PrivacyBox]) -> str:
    blurred = [b.model_dump(mode="json", exclude={"score"}) for b in boxes if b.blur]
    text = json.dumps([RENDER_VERSION, raw_sha256, blurred], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def render(
    row: PrivacyRow, raw_path: Path, work_dir: Path, rgb: np.ndarray | None = None
) -> PrivacyRow:
    """Пишет data/work/<image_id>.jpg по рамкам строки и возвращает строку с sha256."""
    if rgb is None:
        rgb = load_oriented(raw_path)
    sha = save_clean_jpeg(blur_regions(rgb, row.boxes), paths.work_image(row.image_id, work_dir))
    return row.model_copy(
        update={"render_key": render_key(row.raw_sha256, row.boxes), "work_sha256": sha}
    )


# ---------------------------------------------------------------- файл рамок


def load_rows(path: Path = paths.PRIVACY_JSONL) -> dict[str, PrivacyRow]:
    return {r.image_id: r for r in read_jsonl(path, PrivacyRow)} if Path(path).is_file() else {}


def save_rows(path: Path, rows: dict[str, PrivacyRow]) -> None:
    write_text_atomic(path, "".join(rows[k].model_dump_json() + "\n" for k in sorted(rows)))


def active_rows(manifest: Path = paths.MANIFEST_CSV) -> list[ManifestRow]:
    """Фото в работе: не сняты с учёта и не исключены."""
    return [r for r in read_csv(manifest, ManifestRow) if not is_retired(r) and not r.excluded]


# ---------------------------------------------------------------- прогон


@dataclass
class PrivacySummary:
    active: int = 0
    detected: int = 0  # фото, на которых запускался детектор
    rendered: int = 0  # файлов записано в data/work/
    removed: list[str] = field(default_factory=list)  # лишние файлы удалены из data/work/
    faces: int = 0
    plates: int = 0
    manual: int = 0
    photos_with_boxes: int = 0
    reviewed: int = 0
    excluded: list[tuple[str, str]] = field(default_factory=list)  # (image_id, причина)
    problems: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = [
            f"Фото в работе: {self.active}. Детектор запускался: {self.detected}, "
            f"записано в data/work/: {self.rendered}.",
            f"Размыто: лиц {self.faces}, номеров {self.plates}, ручных рамок {self.manual}; "
            f"фото с рамками: {self.photos_with_boxes}.",
            f"Проверено человеком: {self.reviewed} из {self.active}.",
        ]
        if self.removed:
            lines.append(f"Удалены из data/work/ (фото исключено): {', '.join(self.removed)}")
        lines.append(f"Исключены из датасета: {len(self.excluded)}")
        lines += [f"  {i}: {reason}" for i, reason in self.excluded]
        if self.problems:
            lines.append(f"ПРОБЛЕМЫ ({len(self.problems)}):")
            lines += [f"  {p}" for p in self.problems]
        else:
            lines.append("Проверка data/work/: метаданных нет, все фото на месте.")
        return "\n".join(lines)


def check_work(work_dir: Path, active_ids: Iterable[str]) -> list[str]:
    """Пустой список = в data/work/ ровно нужные файлы и ни в одном нет метаданных."""
    active = set(active_ids)
    problems = []
    present = {p.stem: p for p in Path(work_dir).glob("*.jpg")} if Path(work_dir).is_dir() else {}
    for image_id in sorted(active - set(present)):
        problems.append(f"{image_id}: нет файла в data/work/")
    for image_id, p in sorted(present.items()):
        if image_id not in active:
            problems.append(f"{p.name}: лишний файл (фото не в работе)")
        for issue in metadata_problems(p):
            problems.append(f"{p.name}: {issue}")
    return problems


def _now() -> datetime:
    return datetime.now(LOCAL_TZ).replace(microsecond=0)


def run_privacy(
    *,
    manifest: Path = paths.MANIFEST_CSV,
    raw_dir: Path = paths.RAW,
    work_dir: Path = paths.WORK,
    privacy_path: Path = paths.PRIVACY_JSONL,
    detector_factory: Callable[[], Detector] = OnnxDetector,
    detector_version: str = DETECTOR_VERSION,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> PrivacySummary:
    all_rows = read_csv(manifest, ManifestRow)
    active = [r for r in all_rows if not is_retired(r) and not r.excluded]
    rows = load_rows(privacy_path)
    summary = PrivacySummary(active=len(active))
    detector: Detector | None = None

    for n, m in enumerate(active, start=1):
        raw_path = raw_dir / m.source_path
        out = paths.work_image(m.image_id, work_dir)
        row = rows.get(m.image_id)
        need_detect = row is None or row.raw_sha256 != m.sha256 or row.detector != detector_version
        rgb: np.ndarray | None = None
        if need_detect:
            if detector is None:
                detector = detector_factory()
                if detector.version != detector_version:
                    raise PrivacyError(f"Детектор {detector.version}, ожидался {detector_version}")
            rgb = load_oriented(raw_path)
            if rgb.shape[:2] != (m.height, m.width):
                raise PrivacyError(
                    f"{m.image_id}: кадр {rgb.shape[1]}×{rgb.shape[0]}, "
                    f"в манифесте {m.width}×{m.height} — поворот не совпал"
                )
            manual = [b for b in row.boxes if b.kind is BoxKind.MANUAL] if row else []
            row = PrivacyRow(
                image_id=m.image_id,
                raw_sha256=m.sha256,
                width=m.width,
                height=m.height,
                detector=detector.version,
                boxes=(*detector.detect(rgb), *manual),
                reviewed=False,
                processed_at=_now(),
            )
            summary.detected += 1
        assert row is not None
        stale = (
            row.render_key != render_key(row.raw_sha256, row.boxes)
            or not out.is_file()
            or sha256_file(out) != row.work_sha256
        )
        if stale:
            row = render(row, raw_path, work_dir, rgb)
            summary.rendered += 1
        if need_detect or stale:
            rows[m.image_id] = row
            save_rows(privacy_path, rows)  # после каждого фото: обрыв не теряет сделанное
        if on_progress is not None:
            on_progress(n, len(active), m.image_id)

    active_ids = {m.image_id for m in active}
    if Path(work_dir).is_dir():
        for p in sorted(Path(work_dir).glob("kab_*.jpg")):
            if p.stem not in active_ids:
                paths.ensure_writable(p).unlink()
                summary.removed.append(p.stem)

    for m in active:
        r = rows[m.image_id]
        blurred = [b for b in r.boxes if b.blur]
        summary.faces += sum(b.kind is BoxKind.FACE for b in blurred)
        summary.plates += sum(b.kind is BoxKind.PLATE for b in blurred)
        summary.manual += sum(b.kind is BoxKind.MANUAL for b in blurred)
        summary.photos_with_boxes += bool(blurred)
        summary.reviewed += r.reviewed
    summary.excluded = [
        (r.image_id, r.exclude_reason or "") for r in all_rows if r.excluded and not is_retired(r)
    ]
    summary.problems = check_work(work_dir, active_ids)
    return summary
