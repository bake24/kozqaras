"""Фото, которое уходит модели (задача 3.3): по тесту на каждое правило из kab/images.py."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from kab.images import prepare_image, target_size


def jpeg(path: Path, size: tuple[int, int], exif: bool = False) -> Path:
    im = Image.new("RGB", size, (90, 160, 40))
    kwargs = {}
    if exif:
        e = Image.Exif()
        e[0x010F] = "Apple"  # Make
        kwargs["exif"] = e.tobytes()
    im.save(path, "JPEG", **kwargs)
    return path


@pytest.mark.parametrize(
    ("size", "max_side", "want"),
    [
        ((4284, 5712), 2048, (1536, 2048)),  # портрет iPhone
        ((5712, 4284), 2048, (2048, 1536)),  # альбом
        ((2048, 1000), 2048, (2048, 1000)),  # ровно лимит — не трогаем
        ((1200, 1600), 2048, (1200, 1600)),  # меньше — не увеличиваем
        ((4000, 3000), None, (4000, 3000)),  # None = как есть
        ((3000, 1), 2048, (2048, 1)),  # короткая сторона не становится 0
    ],
)
def test_target_size(size: tuple[int, int], max_side: int | None, want: tuple[int, int]) -> None:
    assert target_size(*size, max_side) == want


def test_small_photo_is_sent_byte_for_byte(tmp_path: Path) -> None:
    p = jpeg(tmp_path / "a.jpg", (300, 200))
    sent = prepare_image(p, 2048)
    assert sent.data == p.read_bytes() and not sent.resized
    assert (sent.width, sent.height, sent.mime) == (300, 200, "image/jpeg")


def test_none_keeps_original(tmp_path: Path) -> None:
    p = jpeg(tmp_path / "a.jpg", (3000, 2000))
    assert prepare_image(p, None).data == p.read_bytes()


def test_large_photo_is_downscaled_without_metadata(tmp_path: Path) -> None:
    p = jpeg(tmp_path / "a.jpg", (3000, 4000), exif=True)
    sent = prepare_image(p, 2048)
    assert sent.resized and (sent.width, sent.height) == (1536, 2048)
    with Image.open(io.BytesIO(sent.data)) as im:
        assert im.format == "JPEG" and im.size == (1536, 2048)
        assert not im.getexif() and "icc_profile" not in im.info


def test_downscale_is_deterministic(tmp_path: Path) -> None:
    p = jpeg(tmp_path / "a.jpg", (2500, 2500))
    assert prepare_image(p, 2048).data == prepare_image(p, 2048).data


def test_unknown_format_and_broken_file(tmp_path: Path) -> None:
    bmp = tmp_path / "a.bmp"
    bmp.write_bytes(b"BM")
    with pytest.raises(ValueError, match="формат"):
        prepare_image(bmp, 2048)
    bad = tmp_path / "b.jpg"
    bad.write_bytes(b"not a jpeg")
    with pytest.raises(ValueError, match="Не картинка"):
        prepare_image(bad, 2048)
