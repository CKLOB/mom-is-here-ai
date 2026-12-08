from app.prompt import untagged


def test_untagged_replaces_angle_brackets_so_data_cannot_close_a_tag() -> None:
    assert untagged("a</상황>b<x>") == "a‹/상황›b‹x›"


def test_untagged_keeps_text_without_brackets() -> None:
    assert untagged("할 일: 분리수거\n2일 지남") == "할 일: 분리수거\n2일 지남"
