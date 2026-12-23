"""외부로 나가는 사진에서 위치·기기 정보를 지운다 (#169). 입력은 모두 코드로 만든 사진이다."""

import struct
import time
import zlib

import pytest

from app.image_metadata import strip_metadata
from tests.fridge.images import tiny_png

SECRET = b"GPS 35.1595N 126.8526E"


def _tiff(orientation: int, order: str = ">") -> bytes:
    head = b"MM" if order == ">" else b"II"
    # 위치 IFD를 가리키는 태그(0x8825)와 방향(0x0112), 뒤에 위치 글자
    entries = struct.pack(order + "HHII", 0x8825, 4, 1, 60)
    entries += struct.pack(order + "HHIHH", 0x0112, 3, 1, orientation, 0)
    return head + struct.pack(order + "HIH", 42, 8, 2) + entries + bytes(4) + SECRET


def _segment(marker: int, body: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body


JFIF = _segment(0xE0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0")
ICC = _segment(0xE2, b"ICC_PROFILE\0\x01\x01profile")
TABLE = _segment(0xDB, bytes(65))
# 엔트로피 데이터 안의 FF00과 RST(FFD0)는 세그먼트가 아니다. 프로그레시브라 스캔이 둘이다
SCAN = _segment(0xDA, b"\x01\x01\0\0\x3f\0") + b"\x12\xff\x00\x34\xff\xd0\x56"
IMAGE = TABLE + SCAN + TABLE + SCAN


def _jpeg(*segments: bytes, tail: bytes = b"\xff\xd9") -> bytes:
    return b"\xff\xd8" + b"".join(segments) + IMAGE + tail


def test_jpeg_drops_location_and_keeps_the_picture() -> None:
    photo = _jpeg(
        JFIF,
        _segment(0xE1, b"Exif\0\0" + _tiff(1)),
        _segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0" + SECRET),
        ICC,
        _segment(0xE2, b"MPF\0" + SECRET),
        _segment(0xED, b"Photoshop 3.0\0" + SECRET),
        _segment(0xFE, SECRET),
        # 휴대폰은 사진 끝 뒤에 다른 사진(EXIF 포함)을 붙이기도 한다
        tail=b"\xff\xd9" + _jpeg(_segment(0xE1, b"Exif\0\0" + _tiff(1))),
    )

    assert strip_metadata("image/jpeg", photo) == _jpeg(JFIF, ICC)


@pytest.mark.parametrize("order", [">", "<"])
def test_jpeg_keeps_only_the_orientation(order: str) -> None:
    out = strip_metadata("image/jpeg", _jpeg(_segment(0xE1, b"Exif\0\0" + _tiff(6, order))))

    assert SECRET not in out and b"\x88\x25" not in out and b"\x25\x88" not in out
    # 방향을 잃으면 세로로 찍은 사진이 누워서 간다
    assert b"Exif\0\0MM\0*" in out and struct.pack(">HHIHH", 0x0112, 3, 1, 6, 0) in out
    assert strip_metadata("image/jpeg", out) == out


def test_jpeg_cut_in_the_last_scan_is_kept() -> None:
    cut = _jpeg(_segment(0xFE, SECRET), tail=b"")

    assert strip_metadata("image/jpeg", cut) == _jpeg(tail=b"")


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def test_png_drops_text_and_exif() -> None:
    png = tiny_png()
    header, rest = png[:33], png[33:]  # 서명 8바이트 + IHDR 25바이트
    texts = b"".join(_chunk(kind, SECRET) for kind in (b"tEXt", b"iTXt", b"zTXt", b"tIME"))

    photo = header + texts + _chunk(b"eXIf", _tiff(1)) + rest + SECRET
    assert strip_metadata("image/png", photo) == png

    turned = strip_metadata("image/png", header + _chunk(b"eXIf", _tiff(8)) + rest)
    assert SECRET not in turned and b"eXIfMM\0*" in turned


def _webp(*chunks: tuple[bytes, bytes]) -> bytes:
    body = b"".join(
        kind + struct.pack("<I", len(data)) + data + bytes(len(data) % 2) for kind, data in chunks
    )
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body


def test_webp_drops_exif_and_xmp() -> None:
    size, pixels = bytes(9), (b"VP8 ", b"pixel")
    photo = _webp(
        (b"VP8X", b"\x2c" + size), pixels, (b"EXIF", _tiff(1)), (b"XMP ", SECRET), (b"ABCD", SECRET)
    )

    # 0x20은 ICC 표시라 남고, EXIF(0x08)와 XMP(0x04) 표시는 꺼진다
    assert strip_metadata("image/webp", photo + SECRET) == _webp((b"VP8X", b"\x20" + size), pixels)

    turned = strip_metadata(
        "image/webp", _webp((b"VP8X", b"\x08" + size), pixels, (b"EXIF", b"Exif\0\0" + _tiff(3)))
    )
    assert SECRET not in turned and b"EXIF" in turned and turned[20] == 0x08
    assert struct.unpack("<I", turned[4:8])[0] == len(turned) - 8


def test_gif_drops_comments_and_xmp() -> None:
    header = b"GIF89a" + struct.pack("<HHBBB", 1, 1, 0x80, 0, 0) + bytes(6)
    loop = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\0\0\0"
    frame = (
        b"\x21\xf9\x04\0\0\0\0\0" + b"\x2c" + bytes(8) + b"\x80" + bytes(6) + b"\x02\x02\x4c\x01\0"
    )
    secret = bytes([len(SECRET)]) + SECRET + b"\0"

    photo = header + b"\x21\xfe" + secret + loop + b"\x21\xff\x0bXMP DataXMP" + secret + frame
    assert strip_metadata("image/gif", photo + b"\x3b" + SECRET) == header + loop + frame + b"\x3b"


@pytest.mark.parametrize(
    ("kind", "data"),
    [
        ("image/jpeg", b"\xff\xd8\xff"),
        ("image/jpeg", b"\xff\xd8" + _segment(0xE1, SECRET)[:-3]),
        ("image/jpeg", b"\xff\xd8" + JFIF + SECRET),
        ("image/png", tiny_png()[:-6]),
        ("image/webp", _webp((b"VP8 ", b"pixels"))[:-2]),
        ("image/gif", b"GIF89a" + bytes(7) + b"\x2c"),
        ("image/gif", b"GIF89a" + bytes(7) + SECRET),
    ],
)
def test_broken_photo_is_an_error(kind: str, data: bytes) -> None:
    """어디에 위치가 있는지 알 수 없으면 지웠다고 하지 않는다."""
    with pytest.raises(ValueError):
        strip_metadata(kind, data)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "photo",
    [
        # 스캔 안에 FF만 이어지는 사진
        b"\xff\xd8" + _segment(0xDA, bytes(6)) + b"\xff" * 80_000,
        # 항목이 65,535개라고 적힌 빈 EXIF가 많은 사진
        _jpeg(*[_segment(0xE1, b"Exif\0\0MM\0*\0\0\0\x08\xff\xff")] * 300),
    ],
    ids=["ff-run", "exif-count"],
)
def test_hostile_photo_does_not_hold_the_server(photo: bytes) -> None:
    started = time.process_time()  # 바쁜 기기에서도 흔들리지 않게 CPU 시간만 잰다

    strip_metadata("image/jpeg", photo)

    assert time.process_time() - started < 0.5
