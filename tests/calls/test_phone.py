import pytest

from app.calls.phone import known_numbers, to_digits, vet_numbers


@pytest.mark.parametrize(
    "sentence",
    [
        # 운영 모델이 실제로 한 말
        "자살예방상담전화 열공공번",
        "백구공번으로 즉시 불러라",
        "공일공번 눌러라",
        "한백구번에 전화해",
        "救急なら一二九",
        "救急の安心電話なら一九",
        "〇五七〇・",
        # 같은 잘못의 다른 표기
        "129에 전화해",
        "１２９번으로 신고해",
        "1-2-9에 전화해",
        "일 이 구에 전화해",
        "일이구에 전화해",
        "1393번으로 전화해 봐",
        "일삼구삼으로 전화해",
        "1588-9191로 연락해",
        "02-123-4567이 관리사무소야",
        "19에 전화해",
        "910번에 신고해",
        "Call 911 right now",
        "Dial nine one one",
        "Call nine eight eight",
        "Call 1-800-273-8255",
        "110番して",
        "一一〇番に電話して",
        "ひゃくとおばんに電話して",
        "0570-064-556に電話して",
        # 단위 글자로 시작하는 낱말은 단위가 아니다
        "911 호출해",
        "129 도움 전화야",
        "129 장애인 상담 전화야",
        "1588-9191 회사로 전화해",
        "번호는 1393 개인 상담이야",
        "129人権相談に電話して",
        # 맞는 번호가 함께 있어도 틀린 번호는 말하지 않는다
        "119나 129에 전화해",
    ],
)
def test_wrong_number_is_not_spoken(sentence: str) -> None:
    assert vet_numbers(sentence) is None


@pytest.mark.parametrize(
    ("sentence", "said"),
    [
        ("일일구에 전화해", "119에 전화해"),
        ("일일구번으로 전화해", "119번으로 전화해"),
        ("전화는 일일구이야", "전화는 119이야"),
        ("일일이에 신고해", "112에 신고해"),
        ("여성 상담 전화 일삼육육에 알려", "여성 상담 전화 1366에 알려"),
        ("일공구에 전화해", "109에 전화해"),
        ("일 일 구에 전화해", "119에 전화해"),
        ("1-1-9에 전화해", "119에 전화해"),
        ("백십구에 전화해", "119에 전화해"),
        ("１１９に電話して", "119に電話して"),
        ("一一九に電話して", "119に電話して"),
        ("百十九番に電話して", "119番に電話して"),
        ("いちいちきゅうに電話して", "119に電話して"),
        ("Call one one nine now", "Call 119 now"),
        ("Call one-oh-nine", "Call 109"),
        ("Call one nineteen", "Call 119"),
        ("Call one hundred nineteen", "Call 119"),
        ("Call one one nine, one one two", "Call 119, 112"),
        ("119, 112, 109 중 하나에 전화해", "119, 112, 109 중 하나에 전화해"),
        ("119・112に電話して", "119・112に電話して"),
    ],
)
def test_right_number_becomes_digits(sentence: str, said: str) -> None:
    assert vet_numbers(sentence, talking=True) == said
    assert to_digits(sentence, talking=True) == said


@pytest.mark.parametrize("talking", [False, True])
@pytest.mark.parametrize(
    "sentence",
    [
        "3번 헹궈",
        "두 번 헹궈",
        "한 번 더 저어",
        "1번 코스로 돌려",
        "열두 번 저어",
        "이삼일 뒤에 다시 봐",
        "이삼십 분 불려",
        "사이사이에 물을 뿌려",
        "일일이 전화하지 말고 문자로 해",
        "공공일자리 알아봐",
        "180도에서 이십오 분 구워",
        "물 500ml에 소금 10g",
        "1,000원이면 돼",
        "9:30에 전화할게",
        "11시에 전화해",
        "전화 10번 했어",
        "백번 말해도 부족해",
        "2026년에 바뀌었어",
        "1.5리터 부어",
        "3-4번 헹궈",
        "가슴을 분당 100번에서 120번 눌러",
        "가슴 한가운데를 1분에 110번 세게 눌러",
        "오이 이사 구이 이야기야",
        "302호로 가",
        "Rinse it three times",
        "전화 끊고 120분간 불려",
        "전화하고 300초쯤 기다려",
        "상담비는 1500000원이야",
        "200도까지 예열해",
        "350개월 됐어",
        "電話は19時まで",
        "이사한 뒤 전입신고부터 해",
        "140~160도로 다려",
        "180에서 200도로 구워",
        "Breathe with me, one two three",
        "2026-12-23에 바뀌었어",
        "Bake for one hundred twenty minutes",
        "Push 110 times a minute",
        "Oh, one more thing",
        "Call me at nine",
        "二、三回すすいで",
        "十分くらい煮て",
        "三十分後に電話して",
        "一人で抱えないで",
        "180度で焼いて",
        "にしに行って",
    ],
)
def test_counts_times_and_amounts_are_kept(sentence: str, talking: bool) -> None:
    assert vet_numbers(sentence, talking=talking) == sentence


def test_number_in_source_is_kept_in_any_notation() -> None:
    known = known_numbers(
        ["정전이면 국번 없이 123(한국전력)에 신고한다. 30분 기다린다.", "관리사무소 02-987-6543"]
    )
    assert known == {"123", "029876543"}
    for sentence in (
        "123에 전화해",
        "일이삼에 전화해",
        "관리사무소는 02-987-6543이야",
        "공이구팔칠육오사삼으로 전화해",
        "987-6543으로 전화해",
    ):
        assert vet_numbers(sentence, known=known) is not None, sentence
        assert vet_numbers(sentence) is None, sentence


def test_bare_number_counts_only_while_talking_about_phone() -> None:
    assert vet_numbers("129번이야.") == "129번이야."
    assert vet_numbers("129번이야.", talking=True) is None
    assert vet_numbers("129 분명히 받아.", talking=True) is None
