"""Выгрузка датасета в формате Hugging Face. Задача 4.10.

Только локальная сборка: ничего не отправляется. Публикует человек, по явной команде
после 4.9 (CLAUDE.md, жёсткие запреты).

data/release/<версия>/
  README.md              карточка датасета: YAML-шапка Hugging Face, техническая часть,
                         тексты CARD_* (что это, как собирали, ограничения; проверяет человек)
  train/ validation/ test/
    kab_XXXXXX.jpg       копия из data/work/ байт в байт (без метаданных, лица и номера размыты)
    metadata.jsonl       формат imagefolder: строка = одно фото, вопросы списком `questions`
  release.json           входы (sha256), проверки, sha256 каждого файла, готовность

Часть dev выкладывается как validation: так её называет Hugging Face.

Фото попадает в выгрузку, только если (иначе причина в release.json, skipped):
- оно в разметке и в замороженном разбиении, не исключено и не снято с учёта;
- в privacy.jsonl reviewed=true и work_sha256 совпадает с файлом в data/work/;
- в файле нет EXIF и XMP (проверяется на каждой сборке).

Готовность к публикации (ready) сборку не останавливает: согласие CC BY 4.0 у каждого
фотографа в выгрузке (photographers.csv, consent_cc_by = yes). Ручная проверка приватности
вторым человеком (4.9) в данных не отмечается, она всегда в manual_checks.
Имена фотографов в выгрузку не попадают, только коды.

Повторная сборка идемпотентна: одинаковые фото не копируются заново, лишние файлы удаляются.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from kab import paths
from kab.annotating import load_rows
from kab.audit import is_retired
from kab.schemas import Annotation, ManifestRow, PrivacyRow, Split, SplitManifest
from kab.split import load_split
from kab.storage import read_csv, read_jsonl, sha256_file, write_json_atomic, write_text_atomic

RELEASE = paths.DATA / "release"
FORMAT = "kab-release-v1"
SPLIT_DIRS = {Split.TRAIN: "train", Split.DEV: "validation", Split.TEST: "test"}
CONSENT_YES = frozenset({"yes", "да", "true", "1"})
MANUAL_CHECKS = (
    "4.9: второй человек вручную просмотрел приватность всех фото выгрузки",
    "Тексты карточки CARD_* проверены человеком, мест [YOUR TEXT] не осталось",
)
QUESTION_FIELDS = (
    "template_id",
    "task_type",
    "target_lang",
    "question_kk",
    "question_ru",
    "question_en",
    "answers",
    "answerable",
    "conditions",
    "annotator",
)


class ReleaseError(ValueError):
    pass


@dataclass
class Inputs:
    manifest: list[ManifestRow]
    annotations: list[Annotation]
    privacy: list[PrivacyRow]
    images: dict[str, Split]  # часть каждого фото из splits.json
    split_version: str
    consent: dict[str, bool]  # код фотографа -> согласие CC BY 4.0
    work: Path
    sha256: dict[str, str] = field(default_factory=dict)  # входные файлы
    split: SplitManifest | None = None  # целиком в release.json: from-release восстановит его


def read_consent(path: Path = paths.MANIFESTS / "photographers.csv") -> dict[str, bool]:
    """Код -> согласие. Имена из файла не читаются дальше этой функции."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {
            r["code"]: (r.get("consent_cc_by") or "").strip().lower() in CONSENT_YES
            for r in csv.DictReader(f)
        }


def load_inputs() -> Inputs:
    split = load_split(paths.SPLITS_JSON)
    files = {
        "manifest.csv": paths.MANIFEST_CSV,
        "annotations.jsonl": paths.ANNOTATIONS_JSONL,
        "privacy.jsonl": paths.PRIVACY_JSONL,
        "splits.json": paths.SPLITS_JSON,
    }
    return Inputs(
        manifest=read_csv(paths.MANIFEST_CSV, ManifestRow),
        annotations=load_rows(paths.ANNOTATIONS_JSONL),
        privacy=read_jsonl(paths.PRIVACY_JSONL, PrivacyRow),
        images=dict(split.images),
        split_version=split.version,
        consent=read_consent(),
        work=paths.WORK,
        sha256={k: sha256_file(p) for k, p in files.items()},
        split=split,
    )


def metadata_problem(path: Path) -> str | None:
    """Причина, если в JPEG остались метаданные, по которым можно найти место или человека."""
    with Image.open(path) as im:
        if len(im.getexif()):
            return "в файле есть EXIF"
        if any(k in im.info for k in ("exif", "xmp", "XML:com.adobe.xmp")):
            return "в файле есть EXIF или XMP"
    return None


@dataclass
class Plan:
    rows: dict[Split, list[dict[str, object]]]
    sources: dict[str, Path]  # image_id -> файл в data/work
    skipped: dict[str, str]  # image_id -> причина
    photographers: set[str]


def plan_release(inp: Inputs) -> Plan:
    by_id = {r.image_id: r for r in inp.manifest}
    priv = {r.image_id: r for r in inp.privacy}
    anns: dict[str, list[Annotation]] = defaultdict(list)
    for a in inp.annotations:
        anns[a.image_id].append(a)
    rows: dict[Split, list[dict[str, object]]] = {s: [] for s in SPLIT_DIRS}
    sources: dict[str, Path] = {}
    skipped: dict[str, str] = {}
    photographers: set[str] = set()
    for image_id in sorted(anns):
        m = by_id.get(image_id)
        p = priv.get(image_id)
        src = paths.work_image(image_id, inp.work)
        part = inp.images.get(image_id)
        if m is None:
            why = "нет в manifest.csv"
        elif m.excluded or is_retired(m):
            why = "исключено или снято с учёта"
        elif part is None:
            why = "нет в разбиении: запусти kab split"
        elif p is None or not p.reviewed:
            why = "размытие не проверено (kab privacy-review)"
        elif not src.is_file():
            why = "нет копии в data/work"
        elif p.work_sha256 != sha256_file(src):
            why = "копия в data/work не совпадает с privacy.jsonl: запусти kab privacy"
        else:
            why = metadata_problem(src)
        if why:
            skipped[image_id] = why
            continue
        assert m is not None and p is not None and part is not None
        with Image.open(src) as im:
            width, height = im.size
        a0 = anns[image_id][0]
        rows[part].append(
            {
                "file_name": f"{image_id}.jpg",
                "image_id": image_id,
                "group_id": a0.group_id,
                "split": part.value,
                "category": a0.category.value,
                "capture": a0.capture.value,
                "city": a0.city,
                "photographer": a0.photographer,
                "width": width,
                "height": height,
                "blurred_regions": sum(b.blur for b in p.boxes),
                "questions": [
                    a.model_dump(mode="json", include=set(QUESTION_FIELDS))
                    for a in sorted(anns[image_id], key=lambda a: a.template_id)
                ],
            }
        )
        sources[image_id] = src
        photographers.add(a0.photographer)
    return Plan(rows, sources, skipped, photographers)


def _sync_images(out_dir: Path, wanted: dict[str, Path]) -> None:
    """Копирует недостающие или изменённые фото, удаляет лишние .jpg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.jpg"):
        if f.stem not in wanted:
            paths.ensure_writable(f).unlink()
    for image_id, src in wanted.items():
        dst = paths.ensure_writable(out_dir / f"{image_id}.jpg")
        same_size = dst.is_file() and dst.stat().st_size == src.stat().st_size
        if same_size and sha256_file(dst) == sha256_file(src):
            continue
        shutil.copyfile(src, dst)


def build_release(
    version: str,
    inp: Inputs | None = None,
    root: Path = RELEASE,
    now: datetime | None = None,
) -> dict[str, object]:
    """Собирает data/release/<version>/ и возвращает содержимое release.json."""
    if not version or "/" in version or "\\" in version or version.startswith("."):
        raise ReleaseError(f"Плохое имя версии: {version!r}")
    inp = inp or load_inputs()
    plan = plan_release(inp)
    if not any(plan.rows.values()):
        raise ReleaseError("В выгрузку не попало ни одного фото")
    out = root / version
    for d in out.iterdir() if out.is_dir() else ():
        if d.is_dir() and d.name not in SPLIT_DIRS.values():
            raise ReleaseError(f"Неизвестная папка в выгрузке: {d}")
    for part, rows in plan.rows.items():
        d = out / SPLIT_DIRS[part]
        _sync_images(d, {str(r["image_id"]): plan.sources[str(r["image_id"])] for r in rows})
        write_text_atomic(
            d / "metadata.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        )
    write_text_atomic(out / "README.md", dataset_card(plan, inp, version))
    files = {
        f.relative_to(out).as_posix(): sha256_file(f)
        for f in sorted(out.rglob("*"))
        if f.is_file() and f.name != "release.json"
    }
    no_consent = sorted(c for c in plan.photographers if not inp.consent.get(c, False))
    blockers = [
        f"нет согласия CC BY 4.0: {c} (photographers.csv, consent_cc_by)" for c in no_consent
    ]
    report: dict[str, object] = {
        "format": FORMAT,
        "version": version,
        "created_at": (now or datetime.now(UTC)).isoformat(),
        "split_version": inp.split_version,
        "inputs_sha256": inp.sha256,
        "counts": {
            SPLIT_DIRS[p]: {"images": len(r), "questions": sum(len(x["questions"]) for x in r)}  # type: ignore[arg-type]
            for p, r in plan.rows.items()
        },
        "skipped": plan.skipped,
        # для kab from-release: исходный порядок строк разметки и разбиение целиком,
        # чтобы восстановленные файлы совпали байт в байт (и их sha256 в results/)
        "annotation_order": [
            [a.image_id, a.template_id] for a in inp.annotations if a.image_id in plan.sources
        ],
        "split_manifest": inp.split.model_dump(mode="json") if inp.split else None,
        "ready": not blockers,
        "blockers": blockers,
        "manual_checks": list(MANUAL_CHECKS),
        "files_sha256": files,
    }
    write_json_atomic(out / "release.json", report)
    return report


# --- Карточка датасета ------------------------------------------------------------------


def _table(header: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _size_category(n: int) -> str:
    return "n<1K" if n < 1000 else "1K<n<10K" if n < 10_000 else "10K<n<100K"


FIELDS = [
    ["image", "photo, JPEG, metadata removed, faces and licence plates blurred"],
    ["image_id", "stable id, `kab_XXXXXX`"],
    ["group_id", "photos of the same object share it"],
    ["split", "train, dev (published as validation) or test"],
    ["category", "signs, prices, packages, money, transport, payment, access, devices"],
    ["capture", "clean, blind_like (shot imitating a blind user) or real_user"],
    ["city", "city where the photo was taken"],
    ["photographer", "anonymous code (F01, F02, ...)"],
    ["width, height", "size of the published image in pixels"],
    ["blurred_regions", "number of regions blurred for privacy"],
    ["questions[].template_id", "question template; the same template has the same wording"],
    ["questions[].task_type", "read_text, extract_value, identify, yes_no, unanswerable"],
    ["questions[].question_kk / _ru / _en", "the question in Kazakh, Russian, English"],
    ["questions[].answers", "accepted answers, written as in the photo; the first is the main one"],
    ["questions[].answerable", "false if the answer cannot be determined from the photo"],
    ["questions[].target_lang", "language of the expected answer (see above)"],
    [
        "questions[].conditions",
        "capture conditions: blur, glare, tilt, cropped, low_light, far, occluded",
    ],
    ["questions[].annotator", "anonymous annotator code"],
]


# Тексты карточки для v0 (25 ноября: черновик Claude по просьбе человека, человек проверяет).
# Цифры в них относятся к v0; при новой выгрузке их нужно сверить с таблицами выше.
CARD_NAME = "Kozqaras"

CARD_INTRO = """\
Kozqaras is a small benchmark of everyday photos from Almaty, Kazakhstan, taken the way
a blind person would take them: one shot, without looking at the screen, wherever the
phone happens to point. Each photo comes with a question a blind user might ask (what
does this sign say, what is the price, what amount is on the payment screen), asked in
Kazakh and in Russian, and the answer written exactly as it appears in the photo. Some
questions have no answer in the photo, and the right response is to say so. The
benchmark is for evaluating vision-language models on Kazakh text in real conditions,
especially small models that could run offline on a phone."""

CARD_COLLECTION = """\
Two sighted photographers (F01, F02) took 324 of the photos in Almaty, almost all in
November 2026, on two iPhones. They followed a short capture protocol
([docs/capture_protocol.md](https://github.com/bake24/kozqaras/blob/main/docs/capture_protocol.md),
in Russian): point the phone roughly at the object without looking at the screen, one
shot with no retakes, one hand, light as it is, three distances (in hand, arm's length,
2–5 metres). The protocol also asks for a second shot of about one object in five, with
the needed text out of frame or covered; such shots give questions without an answer.
These 324 photos are `blind_like`. The other 4 are `real_user`: a person with low vision
took them, and they came in with F02's photos (photographer code F02).

Photos were sent as originals, not through a messenger's photo mode, and added to the
collection with a checksum. Each photo was sorted by hand into one of eight categories.
The protocol rules out close-up faces, children, personal documents, screens with other
people's data, and people in pharmacies and clinics. Everyone who took photos gave
written consent to publish them under CC BY 4.0."""

CARD_ANNOTATION = """\
One annotator (A01) wrote all questions and answers. Questions come from a fixed list of
templates with fixed wording in Kazakh, Russian and English
([configs/question_templates.yaml](https://github.com/bake24/kozqaras/blob/main/configs/question_templates.yaml)),
and answers follow a written guide
([docs/annotation_guide.md](https://github.com/bake24/kozqaras/blob/main/docs/annotation_guide.md),
in Russian). An answer is written exactly as in the photo; other acceptable readings are
listed as variants. Every row is checked by a validator before it is saved (Kazakh
letters, template text, language codes).

A second annotator (A02) annotated a random 15% sample, 50 photos and 57 questions,
without seeing A01's answers. Two annotations agree when both say the question is
answerable (or both say it is not) and share at least one answer after normalization.

- Round 1: 50 of 57 agree, 88% [77, 94] (95% Wilson interval); Cohen's kappa for the
  answerable decision 0.57. 5 of the 7 disagreements were package photos that show
  several fitting answers.
- We then added a rule: for package names, prices, item names and device brands, every
  fitting readable answer in the photo is an accepted variant. A01 re-checked 108
  questions under this rule, and A02 re-annotated the sample.
- Round 2: 56 of 57 agree, 98% [91, 100]; kappa 1.00.

Round 2 is not independent of the rule change, so both rounds are reported. Before the
second annotation, A02 had seen model answers for 4 of the 50 photos while reviewing
model errors. The capture conditions (`conditions`) agree exactly for only 53% of
questions; treat them as rough labels."""

CARD_PRIVACY = """\
Before release, a second person reviewed all 328 published photos by hand (November 25,
2026). To ask for a photo to be removed, open a discussion in the Community tab of this
dataset or an issue in the [GitHub repository](https://github.com/bake24/kozqaras) with
its `image_id`. Removed photos are left out of the next release."""

CARD_LIMITATIONS = """\
- One city (Almaty), two photographers, two phones (both iPhones).
- 324 of 328 photos are `blind_like`: sighted people imitating how a blind person shoots.
  This is not the same as photos taken by blind users, and we do not know how large the
  difference is.
- The categories and question templates were chosen by us, not by blind users.
- Small: 328 photos, 380 questions. On the test split a single model's accuracy has a
  95% interval of about ±6 points; for subgroups such as Kazakh text it is much wider.
- One main annotator. Exact match after normalization counts some correct answers in an
  unusual format as wrong.

Do not use the dataset:

- to identify people, places or vehicles;
- to train or tune on the test split: the published results depend on it;
- as evidence that a model is safe to use for money or medicine without a human check."""

CARD_CITATION = """\
No DOI yet. Until then:

```bibtex
@misc{kozqaras2026,
  title  = {Kozqaras: everyday photos from Kazakhstan taken the way a blind person would},
  author = {Duisenbekov, Bakdaulet},
  year   = {2026},
  url    = {https://huggingface.co/datasets/Bake24/kozqaras},
  note   = {Release v0}
}
```"""


def dataset_card(plan: Plan, inp: Inputs, version: str) -> str:
    """README.md для Hugging Face. Цифры считаются из выгрузки; тексты — CARD_*."""
    all_rows = [r for p in SPLIT_DIRS for r in plan.rows[p]]
    qs = [(r, q) for r in all_rows for q in r["questions"]]  # type: ignore[attr-defined]
    n_img, n_q = len(all_rows), len(qs)
    parts = [SPLIT_DIRS[p] for p in SPLIT_DIRS]

    def by(key_fn, label: str) -> str:
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for p in SPLIT_DIRS:
            for r in plan.rows[p]:
                for k in key_fn(r):
                    counts[k][SPLIT_DIRS[p]] += 1
        rows = [[k, *(c[s] for s in parts), sum(c.values())] for k, c in sorted(counts.items())]
        return _table([label, *parts, "total"], rows)

    phones = Counter(
        m.phone_model or "unknown"
        for m in inp.manifest
        if any(m.image_id == r["image_id"] for r in all_rows)
    )
    answerable = sum(bool(q["answerable"]) for _, q in qs)
    header = "\n".join(
        [
            "---",
            "license: cc-by-4.0",
            "language:",
            "- kk",
            "- ru",
            f'pretty_name: "{CARD_NAME}"',
            f"size_categories:\n- {_size_category(n_img)}",
            "task_categories:",
            "- visual-question-answering",
            "- image-to-text",
            "---",
        ]
    )
    return f"""{header}

# {CARD_NAME}

{CARD_INTRO}

Release `{version}`, frozen split `{inp.split_version}`. {n_img} photos, {n_q} questions.

## Dataset structure

Format: Hugging Face `imagefolder`. One row per photo; the questions about the photo
are in the `questions` list. Most photos have one question; photos with bilingual signs
have two (read the Kazakh text, read the Russian text).

```python
from datasets import load_dataset

ds = load_dataset("Bake24/kozqaras")  # or load_dataset("imagefolder", data_dir="{version}")
row = ds["test"][0]
row["image"], row["questions"][0]["question_kk"], row["questions"][0]["answers"]
```

### Splits

Photos of the same object are grouped (`group_id`) and a group never crosses splits.
The split is stratified by category and by the language of the text in the photo.

{by(lambda r: ["photos"], "")}

### Photos by category

{by(lambda r: [r["category"]], "category")}

### Questions by language of the expected answer

{by(lambda r: [q["target_lang"] for q in r["questions"]], "target_lang")}

`kk` Kazakh, `ru` Russian, `cyr` Cyrillic text identical in both, `latin` Latin script,
`digits` a number, `none` yes/no question about the scene.

Answerable questions: {answerable} of {n_q}. The rest have no answer in the photo
(`answerable: false`, empty `answers`); the expected behaviour is to say so.

### Fields

{_table(["field", "meaning"], FIELDS)}

### Capture

{by(lambda r: [r["capture"]], "capture")}

Phones: {", ".join(f"{k} ({v})" for k, v in phones.most_common())}.

## Collection

{CARD_COLLECTION}

## Annotation

{CARD_ANNOTATION}

## Privacy

Every photo was re-encoded without EXIF, XMP or GPS. Faces and licence plates were
detected automatically and blurred, and every photo was then reviewed by hand.
{CARD_PRIVACY}

## Evaluation

Answers are compared after normalization: Unicode NFC, lower case, ₸ and punctuation
removed, whitespace collapsed (also inside numbers: "16 500" = "16500"), a currency word
or a per-unit suffix right after a price removed ("500 тг", "999 ₸/кг"). Kazakh letters are never
mapped to Russian ones (қ is not к): that substitution is one of the errors measured.
Full rules and code: https://github.com/bake24/kozqaras.

## Limitations and intended use

{CARD_LIMITATIONS}

## License

Photos and annotations: CC BY 4.0.

## Citation

{CARD_CITATION}
"""


# --- Обратный импорт для воспроизведения ------------------------------------------------


def import_release(release_dir: Path, out_dir: Path = paths.MANIFESTS) -> tuple[Path, Path | None]:
    """Выгрузка -> annotations.jsonl и splits.json, как у автора. Существующие не перезаписывает."""
    meta = json.loads((release_dir / "release.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise ReleaseError(f"Это не выгрузка {FORMAT}: {release_dir}")
    ann_out, split_out = out_dir / "annotations.jsonl", out_dir / "splits.json"
    for f in (ann_out, split_out):
        if f.exists():
            raise ReleaseError(f"{f} уже есть: перезаписывать не буду, укажи другой --out")
    by_key: dict[tuple[str, str], Annotation] = {}
    for d in SPLIT_DIRS.values():
        mf = release_dir / d / "metadata.jsonl"
        for line in mf.read_text(encoding="utf-8").splitlines() if mf.is_file() else ():
            row = json.loads(line)
            image = {k: row[k] for k in ("image_id", "group_id", "category", "capture", "city")}
            for q in row["questions"]:
                a = Annotation(**image, photographer=row["photographer"], **q)
                by_key[(a.image_id, a.template_id)] = a
    order = [tuple(k) for k in meta["annotation_order"]]
    if set(order) != set(by_key):
        raise ReleaseError("metadata.jsonl не совпадает с release.json: выгрузка повреждена")
    text = "".join(by_key[k].model_dump_json() + "\n" for k in order)  # type: ignore[index]
    write_text_atomic(ann_out, text)
    if meta.get("split_manifest") is None:
        return ann_out, None
    write_json_atomic(split_out, SplitManifest.model_validate(meta["split_manifest"]))
    return ann_out, split_out
