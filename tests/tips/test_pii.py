import pytest

from app.tips.pii import Pii, find_pii, mask


def spans(text: str) -> list[tuple[str, str]]:
    return [(p.type, text[p.start : p.end]) for p in find_pii(text)]


@pytest.mark.parametrize(
    "text, found",
    [
        ("연락은 010-1234-5678로", "010-1234-5678"),
        ("01012345678 문자 주세요", "01012345678"),
        ("011 123 4567", "011 123 4567"),
        ("010.1234.5678", "010.1234.5678"),
        ("+82 10-1234-5678", "+82 10-1234-5678"),
        ("집 02-123-4567", "02-123-4567"),
        ("가게 031-1234-5678", "031-1234-5678"),
        ("070-1234-5678", "070-1234-5678"),
    ],
)
def test_finds_phone_numbers(text: str, found: str) -> None:
    assert spans(text) == [("phone", found)]


@pytest.mark.parametrize(
    "text, found",
    [
        ("메일 mom.cook@example.co.kr 로", "mom.cook@example.co.kr"),
        ("a_b+tip@naver.com", "a_b+tip@naver.com"),
    ],
)
def test_finds_emails(text: str, found: str) -> None:
    assert spans(text) == [("email", found)]


@pytest.mark.parametrize(
    "text, found",
    [
        ("주민번호 900101-1234567", "900101-1234567"),
        ("0512312345678", "0512312345678"),
        ("901231-2******", "901231-2******"),
        ("외국인 020229-5123456", "020229-5123456"),
    ],
)
def test_finds_resident_registration_numbers(text: str, found: str) -> None:
    assert spans(text) == [("rrn", found)]


@pytest.mark.parametrize(
    "text, found",
    [
        ("역삼동 123-45번지", "역삼동 123-45번지"),
        ("상도리 7번지에서", "상도리 7번지"),
        ("우리 101동 1203호", "101동 1203호"),
        ("3동1004호", "3동1004호"),
        ("서울 테헤란로 427", "테헤란로 427"),
        ("세종대로 110에서 만나요", "세종대로 110"),
        ("성미산로12길 3", "성미산로12길 3"),
        ("중앙로 12-3, 2층", "중앙로 12-3"),
    ],
)
def test_finds_street_addresses(text: str, found: str) -> None:
    assert spans(text) == [("address", found)]


@pytest.mark.parametrize(
    "text, found",
    [
        ("국민 123456-01-123456로 보내주세요", "123456-01-123456"),
        ("신한 110-123-456789", "110-123-456789"),
        ("우리 1002-123-456789", "1002-123-456789"),
        ("계좌 3333012345678", "3333012345678"),
    ],
)
def test_finds_account_numbers(text: str, found: str) -> None:
    assert spans(text) == [("account", found)]


@pytest.mark.parametrize(
    "text",
    [
        "2026-12-08에 담갔어요",
        "2026.12.08 기준",
        "20261208 구매",
        "12/08 14:30",
        "10,000원이면 충분",
        "1,250,000원짜리 냉장고",
        "가격 9900원",
        "1588-1234 고객센터",
        "베이킹소다 2큰술, 물 500ml",
        "3동 건물 앞",
        "운동 10-15분",
        "202호실",
        "1/2컵 넣고 30분",
        "990101 이라는 숫자",
        "메일 주소는 @ 뒤에",
        "모델명 SKU-2026-1208",
        "3번길 따라 5분",
        "가로 30cm 세로 20cm",
        "그대로 5분 두세요",
        "앞으로 3일은 괜찮아요",
        "찬물로 2번 헹궈요",
        "세종대로 가는 길",
        "골목길 2개 지나서",
        "1,000원으로 3개",
        "2026년 12월 8일",
    ],
)
def test_ignores_dates_prices_and_ordinary_numbers(text: str) -> None:
    assert find_pii(text) == []


def test_rejects_rrn_with_impossible_birth_date() -> None:
    assert [p.type for p in find_pii("901332-1234567")] != ["rrn"]


def test_reports_every_finding_in_text_order() -> None:
    text = "010-1111-2222 또는 a@b.kr, 101동 1203호"

    assert spans(text) == [
        ("phone", "010-1111-2222"),
        ("email", "a@b.kr"),
        ("address", "101동 1203호"),
    ]


def test_mask_replaces_each_finding_with_its_label() -> None:
    text = "010-1111-2222로 연락, 101동 1203호"

    assert mask(text, find_pii(text)) == "[전화번호]로 연락, [주소]"


def test_mask_without_findings_returns_text() -> None:
    assert mask("그대로", []) == "그대로"


def test_pii_offsets_index_the_original_text() -> None:
    assert find_pii("메일 a@b.kr") == [Pii(type="email", start=3, end=9)]


@pytest.mark.parametrize("ch", ["\ufe0f", "\u3164", "\u200b", "\u2800"], ids=ascii)
def test_invisible_characters_are_ignored_but_offsets_follow_the_original(ch: str) -> None:
    secret = ch.join("010-1234-5678")
    text = f"문의❤️{ch} {secret}{ch}로 연락☀️"

    assert spans(text) == [("phone", secret)]
    assert mask(text, find_pii(text)) == f"문의❤️{ch} [전화번호]{ch}로 연락☀️"


def test_blank_character_after_a_digit_does_not_hide_a_phone_number() -> None:
    # 붙여 읽으면 계좌번호 모양이라 앞 숫자까지 합쳐 가린다
    text = "1\u3164010-1234-5678"

    assert spans(text) == [("phone", text)]


def test_zero_width_and_blank_characters_in_one_text_do_not_hide_a_phone_number() -> None:
    text = "1\u316401\u200b0-1234-5678"

    assert spans(text) == [("phone", text)]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("010-1234\u3164010-1234-5678", "phone"),
        ("010-1234-5678@example.com", "phone"),
    ],
    ids=["two-views", "two-patterns"],
)
def test_overlapping_findings_are_masked_as_one(text: str, kind: str) -> None:
    text = f"문의 {text} 로"

    assert spans(text) == [(kind, text[3:-2])]
    assert mask(text, find_pii(text)) == "문의 [전화번호] 로"
