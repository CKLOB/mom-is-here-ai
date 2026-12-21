"""프롬프트 태그 안에 넣는 사용자 데이터 처리 (ADR 0002 프롬프트 주입 방지)."""

import re
import unicodedata


def untagged(text: str) -> str:
    """태그 안 문자열이 태그를 닫고 지시를 끼워 넣지 못하게 꺾쇠를 바꾼다."""
    return text.replace("<", "‹").replace(">", "›")


def clean_user_text(text: str, *, max_length: int, multiline: bool = False) -> str:
    """프롬프트 데이터용 사용자 문자열에서 제어문자·과도한 길이·꺾쇠를 정리한다."""
    if not multiline:
        normalized = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        stripped = "".join(ch for ch in normalized if unicodedata.category(ch) not in ("Cc", "Cf"))
        collapsed = " ".join(stripped.split())
        return untagged(collapsed[:max_length].rstrip())

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    stripped = "".join(
        ch for ch in normalized if ch == "\n" or unicodedata.category(ch) not in ("Cc", "Cf")
    )
    lines = [re.sub(r" +", " ", line).strip() for line in stripped.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return untagged(collapsed[:max_length].rstrip())
