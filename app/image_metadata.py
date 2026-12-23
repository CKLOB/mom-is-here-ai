"""사진을 외부 모델로 보내기 전에 위치·기기 정보(EXIF, XMP, IPTC, 글)를 지운다 (#169).

그림 데이터는 다시 압축하지 않고 그대로 옮긴다. 남겨도 되는 조각만 옮기고 모르는 조각은 버린다.
방향은 남긴다. 지우면 세로로 찍은 사진이 누워서 간다.
"""

import re
import struct
import zlib

from app.llm import ImageType

_EXIF = b"Exif\0\0"
# 스캔 데이터의 끝. FF00(글자 FF)과 RST(FFD0~D7)는 데이터의 일부다
_SCAN_END = re.compile(rb"\xff[^\x00\xff\xd0-\xd7]", re.DOTALL)
# JPEG의 APPn 중 그림을 바르게 보이는 데 필요한 것
_JPEG_KEPT = {0xE0: b"JFIF\0", 0xE2: b"ICC_PROFILE\0", 0xEE: b"Adobe"}
_PNG_KEPT = {b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"cICP", b"sBIT"}
_WEBP_KEPT = {b"VP8X", b"VP8 ", b"VP8L", b"ALPH", b"ANIM", b"ANMF", b"ICCP"}
_WEBP_EXIF, _WEBP_XMP = 0x08, 0x04


def strip_metadata(kind: ImageType, data: bytes) -> bytes:
    """메타데이터를 지운 사진. 구조를 읽을 수 없으면 ValueError다."""
    strip = {
        "image/jpeg": _jpeg,
        "image/png": _png,
        "image/webp": _webp,
        "image/gif": _gif,
    }[kind]
    try:
        return strip(data)
    except IndexError as e:
        raise ValueError("사진이 중간에 끊겼습니다") from e


def _take(data: bytes, start: int, size: int) -> bytes:
    if start + size > len(data):
        raise ValueError("사진이 중간에 끊겼습니다")
    return data[start : start + size]


def _orientation(tiff: bytes) -> bytes:
    """방향만 담은 새 EXIF(TIFF). 방향이 없거나 바로 선 사진이면 빈 값이다."""
    big = tiff[:2] == b"MM"

    def number(at: int, size: int) -> int:
        return int.from_bytes(tiff[at : at + size], "big" if big else "little")

    first = number(4, 4)
    # 적힌 항목 수를 믿지 않고 실제로 있는 데까지만 본다
    end = min(first + 2 + 12 * number(first, 2), len(tiff))
    for entry in range(first + 2, end, 12):
        if number(entry, 2) == 0x0112 and 2 <= number(entry + 8, 2) <= 8:
            value = number(entry + 8, 2)
            return b"MM\0*" + struct.pack(">IHHHIHHI", 8, 1, 0x0112, 3, 1, value, 0, 0)
    return b""


def _jpeg(data: bytes) -> bytes:
    out, at = bytearray(data[:2]), 2
    while True:
        if data[at] != 0xFF:
            raise ValueError("JPEG 구조가 아닙니다")
        while data[at + 1] == 0xFF:
            at += 1
        marker = data[at + 1]
        if marker == 0xD9:  # 사진의 끝. 뒤에 붙은 다른 사진이나 기기 정보는 버린다
            return bytes(out + b"\xff\xd9")
        size = int.from_bytes(_take(data, at + 2, 2))
        segment = _take(data, at, max(size, 2) + 2)
        body = segment[4:]
        at += len(segment)
        if marker == 0xE1 and body.startswith(_EXIF):
            if tiff := _orientation(body[len(_EXIF) :]):
                exif = _EXIF + tiff
                out += b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif
        elif marker in _JPEG_KEPT:
            if body.startswith(_JPEG_KEPT[marker]):
                out += segment
        elif not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            out += segment
        if marker == 0xDA:
            end = _SCAN_END.search(data, at)
            out += data[at : end.start() if end else None]
            if not end:  # 끝이 잘린 사진. 남은 것은 그림 데이터뿐이다
                return bytes(out)
            at = end.start()


def _png(data: bytes) -> bytes:
    out, at = bytearray(data[:8]), 8
    while True:
        size = int.from_bytes(_take(data, at, 4))
        chunk = _take(data, at, size + 12)
        kind = chunk[4:8]
        at += len(chunk)
        if kind == b"eXIf":
            if tiff := _orientation(chunk[8:-4]):
                body = kind + tiff
                out += struct.pack(">I", len(tiff)) + body + struct.pack(">I", zlib.crc32(body))
        elif kind[:1].isupper() or kind in _PNG_KEPT:  # 대문자로 시작하면 그림에 꼭 필요한 조각이다
            out += chunk
        if kind == b"IEND":
            return bytes(out)


def _webp(data: bytes) -> bytes:
    end = 8 + int.from_bytes(data[4:8], "little")
    out, at, exif = bytearray(), 12, b""
    while at < end:
        size = int.from_bytes(_take(data, at + 4, 4), "little")
        chunk = _take(data, at, 8 + size + size % 2)
        kind = chunk[:4]
        at += len(chunk)
        if kind == b"EXIF":
            exif = _orientation(chunk[8:].removeprefix(_EXIF))
        elif kind in _WEBP_KEPT:
            out += chunk
    if exif:
        out += b"EXIF" + struct.pack("<I", len(exif)) + exif
    if out[:4] == b"VP8X":
        out[8] = out[8] & ~(_WEBP_EXIF | _WEBP_XMP) | (_WEBP_EXIF if exif else 0)
    return b"RIFF" + struct.pack("<I", len(out) + 4) + b"WEBP" + bytes(out)


def _gif(data: bytes) -> bytes:
    def table(flags: int) -> int:
        return 3 * 2 ** ((flags & 7) + 1) if flags & 0x80 else 0

    at = 13 + table(data[10])
    out = bytearray(_take(data, 0, at))
    while data[at] != 0x3B:
        start, label = at, data[at + 1]
        if data[at] == 0x2C:  # 그림
            at += 11 + table(data[at + 9])
        elif data[at] == 0x21:  # 확장
            at += 2
        else:
            raise ValueError("GIF 구조가 아닙니다")
        first = data[at + 1 : at + 12]
        while data[at]:
            at += data[at] + 1
        at += 1
        image = data[start] == 0x2C
        if image or label == 0xF9 or (label == 0xFF and first == b"NETSCAPE2.0"):
            out += data[start:at]
    return bytes(out + b"\x3b")
