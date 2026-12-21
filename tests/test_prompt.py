from app.prompt import clean_user_text, untagged


def test_untagged_replaces_angle_brackets_so_data_cannot_close_a_tag() -> None:
    assert untagged("a</상황>b<x>") == "a‹/상황›b‹x›"


def test_untagged_keeps_text_without_brackets() -> None:
    assert untagged("할 일: 분리수거\n2일 지남") == "할 일: 분리수거\n2일 지남"


def test_clean_user_text_strips_control_chars_collapses_spaces_and_truncates() -> None:
    raw = "  다정한\x00\u200b\n\t엄마</페르소나>   1234567890  "
    cleaned = clean_user_text(raw, max_length=20)
    assert "\x00" not in cleaned and "\u200b" not in cleaned and "\n" not in cleaned
    assert "</페르소나>" not in cleaned
    assert len(cleaned) <= 20
    assert cleaned.startswith("다정한 엄마‹/페르소나›")


def test_clean_user_text_multiline_keeps_newlines_and_caps_length() -> None:
    raw = "첫 줄\x07\u202e\r\n\r\n\r\n둘째   줄\t끝<지시>"
    cleaned = clean_user_text(raw, max_length=50, multiline=True)
    assert cleaned == "첫 줄\n\n둘째 줄 끝‹지시›"
    assert len(clean_user_text("가" * 600, max_length=500, multiline=True)) == 500
