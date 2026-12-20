"""프롬프트 태그 안에 넣는 사용자 데이터 처리 (ADR 0002 프롬프트 주입 방지)."""


def untagged(text: str) -> str:
    """태그 안 문자열이 태그를 닫고 지시를 끼워 넣지 못하게 꺾쇠를 바꾼다."""
    return text.replace("<", "‹").replace(">", "›")
