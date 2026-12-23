import pytest

from app.fragments import (
    has_english_or_code,
    has_foreign_or_code,
    remove_fragments,
    remove_fragments_from_stream,
)


@pytest.mark.parametrize(
    ("text", "read"),
    [
        # 지우면 자연스러운 조각
        ("저녁=time쯤 됐네", "저녁쯤 됐네"),
        ("지금 저녁$file무렵인데", "지금 저녁무렵인데"),
        ("지금 저녁${file}무렵인데", "지금 저녁무렵인데"),
        ("잠깐 숨 고를 시간-have 있어?", "잠깐 숨 고를 시간 있어?"),
        ("속fully 답답했는데", "속 답답했는데"),
        ("마음really은 어때?", "마음은 어때?"),
        ("서울=city로 가자", "서울로 가자"),
        ("날씨.getTime()는 어때?", "날씨는 어때?"),
        # 조사가 어긋나거나 뜻이 바뀌면 지우지 않는다 ("저녁야", "속한")
        ("이제 저녁.getTime야", "이제 저녁.getTime야"),
        ("저녁=time는 먹었어?", "저녁=time는 먹었어?"),
        ("날씨=weather은 어때?", "날씨=weather은 어때?"),
        ("속fully한 얘기", "속fully한 얘기"),
        # 조각마다 따로 정한다
        ("저녁=time쯤 속fully한 얘기", "저녁쯤 속fully한 얘기"),
    ],
)
def test_fragment_is_removed_only_when_natural(text: str, read: str) -> None:
    assert remove_fragments(text) == read


@pytest.mark.parametrize(
    "text",
    [
        "LED등 켰어?",
        "USB로 충전해.",
        "KF94 마스크 써.",
        "마스크는KF94로 써.",
        "pH가 낮아.",
        "세제pH는 중성이야.",
        "30cm쯤 띄워.",
        "약30cm 띄워.",
        "몇cm야?",
        "몇kcal야?",
        "혈압은 몇mmHg야?",
        "A/S 맡겨.",
        "무상A/S 돼.",
        "비타민C랑 비타민B12 먹어.",
        "T자 모양이야.",
        "e-메일 보내.",
        "K-공감 봤어?",
        "LG전자랑 iPhone으로 해.",
        "애플iPhone이야.",
        "아이폰pro로 찍어.",
        "카카오talk으로 보내.",
        "마켓kurly에서 사.",
        "네이버.com에서 찾아.",
        "사진.jpg를 열어.",
        "글루텐-free 빵이야.",
        "회원only 할인이야.",
        "운동ing 중이야?",
        "커피time 어때?",
        "넷플릭스 really 재밌어?",
        "합계=3이야.",
        "저녁은 먹었어?",
        "",
    ],
)
def test_normal_expression_is_kept(text: str) -> None:
    assert remove_fragments(text) == text


def test_english_word_the_user_said_is_kept() -> None:
    text = "아까 말한-Really 그 노래? 속fully 답답했어."
    assert (
        remove_fragments(text.lower(), "Really라는 노래 들었어")
        == "아까 말한-really 그 노래? 속 답답했어."
    )
    assert remove_fragments("저녁=time쯤 됐네", "time이 무슨 뜻이야?") == "저녁=time쯤 됐네"
    # 낱말의 일부만 같으면 사용자가 쓴 말이 아니다
    assert remove_fragments("저녁=time쯤 됐네", "sometimes가 뭐야?") == "저녁쯤 됐네"


@pytest.mark.parametrize(
    "text",
    [
        # 운영 모델에서 나온 안부
        "저녁meal 시간인데 지금 뭐 하고 있어?",
        "이맘때 해가 금방 지는데, Body 따뜻하게 하고 있는지 궁금하다.",
        "응,/connection됐네. 저녁은 드셨어?",
        "저녁=time쯤 됐네",
        "이제 저녁.getTime야",
        "지금 저녁$file무렵인데",
        "잠깐 숨 고를 시간-have 있어?",
        "속fully 답답했는데",
        # 정상 표현도 사용자가 쓴 적 없으면 걸린다
        "USB로 충전은 했어?",
        *(f"저녁{symbol} 먹었어?" for symbol in "=${}<>_\\/"),
    ],
)
def test_check_in_rejects_any_unsaid_english_or_code_symbol(text: str) -> None:
    assert has_english_or_code(text)


def test_check_in_accepts_korean_and_english_the_user_said() -> None:
    assert not has_english_or_code("저녁 7시 30분인데, 밥은 먹었어? 궁금해서~")
    assert not has_english_or_code("usb는 찾았어?", "USB를 잃어버렸어")
    assert has_english_or_code("USB랑 LED는 샀어?", "USB를 사야 해")
    # 코드 기호는 사용자가 썼어도 걸린다
    assert has_english_or_code("A/S는 맡겼어?", "A/S 맡겨야 해")


@pytest.mark.parametrize(
    "text",
    [
        # 운영 모델에서 나온 브리핑 문구 (#121)
        "길이 slowed 될 수 있습니다",
        "out길은 미끄러워요",
        "평소보다elay 느릴 수 있어요",
        "산성的东西을 섞지 마세요",
        "오늘은 とても 추워요",
        "오늘은 очень 추워요",
        "저녁=time쯤 돌려요",
        "빨래/세탁 해요",
    ],
)
def test_notice_rejects_unsaid_foreign_or_code(text: str) -> None:
    assert has_foreign_or_code(text, "빨래")


@pytest.mark.parametrize(
    "text",
    [
        "최저 -3℃, 최고 5.5°C예요. 강수확률 80%!",
        "10:00~11:30 치과, 12/8 오후 3시 · 우산 챙겨요 ☂️",
        "① 빨래ㆍ청소 ½만 해도 돼요 ㅎㅎ",
    ],
)
def test_notice_accepts_normal_symbols(text: str) -> None:
    assert not has_foreign_or_code(text)


def test_notice_accepts_foreign_words_the_user_wrote() -> None:
    user_text = "A/S 맡기기\nNetflix 해지\n東京駅 カフェ"
    assert not has_foreign_or_code("a/s 맡기고 netflix도 해지해요. 東京 カフェ도요.", user_text)
    # 낱말의 일부만 같거나 사용자가 쓰지 않은 글자는 걸린다
    assert has_foreign_or_code("net 해지해요", user_text)
    assert has_foreign_or_code("京東 가요", user_text)


def _streamed(text: str, size: int, user_text: str = "") -> str:
    chunks = [text[i : i + size] for i in range(0, len(text), size)]
    return "".join(remove_fragments_from_stream(chunks, user_text))


@pytest.mark.parametrize("size", [1, 2, 3, 5, 100])
@pytest.mark.parametrize(
    ("text", "read"),
    [
        ("저녁=time쯤 됐네", "저녁쯤 됐네"),
        ("오늘은 마음really은 어때?\n속fully 답답했는데", "오늘은 마음은 어때?\n속 답답했는데"),
        ("지금 저녁${file}무렵인데", "지금 저녁무렵인데"),
        ("잠깐 숨 고를 시간-have", "잠깐 숨 고를 시간"),
        # 정상 표현은 어디서 잘려도 그대로다
        *(
            (text, text)
            for text in (
                "카카오talk으로 보내고 LED등 켜. 약30cm 띄우고 3kg만 넣어.",
                "네이버.com이나 https://example.com/빨래=time?q=세탁$file 에서 봐.",
                "불이 나면 밖으로 나가서 119에 전화해. 힘들면 109야.",
                "번호=tel119 로 전화해.",
                "I have\u3000it. 오늘은 추워。  \n\n끝",
                "",
            )
        ),
    ],
)
def test_stream_reads_the_same_wherever_it_is_split(text: str, read: str, size: int) -> None:
    assert _streamed(text, size) == read


def test_stream_holds_only_a_possible_fragment() -> None:
    chunks = ["밥은 ", "먹었어", "? 저녁", "really", "은", " 뭐야."]
    out = list(remove_fragments_from_stream(chunks))
    assert out == ["밥은 ", "먹었어", "? 저녁", "은 뭐야."]
    # 마침표를 먼저 보냈으면 그 뒤의 조각은 놓친다. 보낸 글자와 어긋나게 고치지 않는다
    assert list(remove_fragments_from_stream(["날씨.", "getTime()는"])) == ["날씨.", "getTime()는"]


def test_stream_keeps_english_the_user_said() -> None:
    assert _streamed("저녁=time쯤 됐네", 2, "time이 무슨 뜻이야?") == "저녁=time쯤 됐네"


FOREIGN_WORDS = [
    # 운영 모델에서 나온 통화 답 (#184)
    ("아니, 나는 AI야. адам", "아니, 나는 AI야. "),
    ("오늘은 очень 추워. 119에 전화해.", "오늘은 추워. 119에 전화해."),
    ("밥은 먹었어? 东西 とても как-то 푹 쉬어.", "밥은 먹었어? 푹 쉬어."),
    ("адам. 푹 쉬어.", "푹 쉬어."),
    ("푹 쉬어 (Доброе утро) 알았지?", "푹 쉬어 알았지?"),
    ("푹 쉬어. я\n\n잘 자.", "푹 쉬어. \n\n잘 자."),
    ("สวัสดี 푹 쉬어.", "푹 쉬어."),
    # 애매하면 그대로 둔다: 한글·로마자에 붙은 말, 조사가 이어지는 말, 한 글자 한자·기호, 따옴표
    *(
        (text, text)
        for text in (
            "김치(辛奇)랑 산성东西을 봐.",
            "Tシャツ 입고 café 가자. PT 끝나면 KTX 타.",
            "그 말은 спасибо 라고 해.",
            "спасибо 는 고맙다는 뜻이야.",
            "中 사이즈로 사. 원주율은 π 야. β 차단제야.",
            "'спасибо' 이렇게 써.",
            "최저 -3℃, ① 빨래 ½만 해. ㅎㅎ ☂️",
        )
    ),
]


@pytest.mark.parametrize(("text", "read"), FOREIGN_WORDS)
def test_separate_foreign_word_is_removed(text: str, read: str) -> None:
    assert remove_fragments(text) == read


@pytest.mark.parametrize("size", [1, 2, 3, 5, 100])
@pytest.mark.parametrize(("text", "read"), FOREIGN_WORDS)
def test_stream_removes_separate_foreign_word(text: str, read: str, size: int) -> None:
    assert _streamed(text, size) == read


@pytest.mark.parametrize(
    ("text", "user_text"),
    [
        ("ありがとう 이렇게 말하면 돼.", "고마워가 일본어로 뭐야?"),
        ("Спасибо 이렇게 말하면 돼.", "외국어로 인사하고 싶어"),
        ("謝謝 이렇게 말하면 돼.", "이거 번역해 줘"),
        ("京東 가는 길이야.", "東京駅 어떻게 가?"),
        ("さくら 가자.", "桜 보러 갈래"),
    ],
)
def test_foreign_word_is_kept_when_the_user_asked_or_wrote_the_script(
    text: str, user_text: str
) -> None:
    assert remove_fragments(text, user_text) == text
    assert _streamed(text, 2, user_text) == text


def test_user_script_does_not_keep_another_script() -> None:
    assert remove_fragments("東京 가자. адам", "東京駅 어떻게 가?") == "東京 가자. "


def test_foreign_word_in_the_reference_is_kept() -> None:
    # 참고자료의 "외국어" 지시나 다른 낱말 때문에 섞인 말까지 남기지는 않는다
    reference = "외국어를 섞지 않는다. 신김치 酸泡菜"
    text = "신김치 酸泡菜 볶아. адам"
    assert remove_fragments(text, "", reference) == "신김치 酸泡菜 볶아. "
    assert "".join(remove_fragments_from_stream([text], "", reference)) == "신김치 酸泡菜 볶아. "


def test_stream_does_not_hold_korean_and_never_ends_empty() -> None:
    chunks = ["밥은 ", "먹었어? ", "ад", "ам", " 푹 ", "쉬어"]
    assert list(remove_fragments_from_stream(chunks)) == ["밥은 ", "먹었어? ", "푹 ", "쉬어"]
    # 지우면 빈 답이 되면 받은 그대로 보낸다
    assert list(remove_fragments_from_stream(["ад", "ам"])) == ["адам"]
