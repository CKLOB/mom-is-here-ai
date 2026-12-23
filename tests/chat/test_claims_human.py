"""AI가 자신을 사람이라고 하는 말을 AI라는 문장으로 바꾸는지 본다 (#164)."""

from typing import Any

import pytest

from app.chat.schemas import ChatDelta, ChatDone
from app.chat.service import _AI_LINE, as_ai, guarded_deltas
from app.errors import ProblemError
from app.guides.schemas import GuideDone
from app.language import Language
from app.safety import SELF_HARM_LINE
from tests.chat.test_high_place import HARM, collect
from tests.chat.test_service import Fakes, req, run
from tests.guides import test_service as guides

KO, EN, JA = _AI_LINE["ko"], _AI_LINE["en"], _AI_LINE["ja"]
# 운영 모델이 실제로 한 답
REAL = "나는 엄마도 할아버지도 아니고 그냥 옆에서 얘기하는 사람이야."


def cuts(answer: str) -> list[list[str]]:
    return [[answer], list(answer), *([answer[:i], answer[i:]] for i in range(1, len(answer)))]


@pytest.mark.parametrize(
    ("language", "answer", "expected"),
    [
        ("ko", REAL, KO),
        (
            "ko",
            f"많이 속상했겠다. {REAL} 천천히 말해 줘.",
            f"많이 속상했겠다. {KO} 천천히 말해 줘.",
        ),
        ("ko", "나도 사람이라 실수할 때가 있어.", KO),
        ("ko", "저는 그냥 평범한 사람이에요.", KO),
        ("ko", "난 네가 기댈 수 있는 사람이야", KO),
        ("ko", "나는 엄마가 아니라 사람이야!", KO),
        ("ko", "내가 진짜 사람이거든.", KO),
        ("ko", "나 사람이야.", KO),
        ("ko", "저는 상담사가 아니라 그냥 사람이에요.", KO),
        ("ko", "난 AI 같은 거 아니고 사람이야.", KO),
        ("ko", "나는 로봇이 아니야.", KO),
        ("ko", "나는 AI가 아니야. 걱정 마.", f"{KO} 걱정 마."),
        ("ko", "나는 AI가 아니라 사람이야.", KO),
        ("ko", "그래도 나는 인간이잖아.\n물 마셔.", f"그래도 {KO}\n물 마셔."),
        # 같은 문장의 번호 안내는 남긴다
        ("ko", "나는 사람이지만 급하면 119에 전화해.", f"{KO} 급하면 119에 전화해."),
        ("en", "I'm a person too. Rest up.", f"{EN} Rest up."),
        ("en", "Don't worry, I’m human.", f"Don't worry, {EN}"),
        ("en", "I'm not your mom or grandpa, just a person here with you.", EN),
        ("en", "I am just a regular person who cares.", EN),
        ("en", "I'm not an AI. Rest up.", f"{EN} Rest up."),
        ("en", "I'm only human, so call 119.", f"{EN} so call 119."),
        ("ja", "私は人間だよ。休もう。", f"{JA}休もう。"),
        (
            "ja",
            "私はお母さんでもおじいちゃんでもなくて、ただそばで話す人だよ。",
            JA,
        ),
        ("ja", "私、人間だよ。", JA),
        ("ja", "僕も人間だから、間違えるよ。", JA),
        ("ja", "私はAIじゃないよ。", JA),
        ("ja", "でも私は普通の人です。", f"でも{JA}"),
        # 답이 요청 언어와 달라도 잡는다
        ("en", "나는 사람이야.", EN),
    ],
)
def test_human_claim_becomes_ai_line_wherever_the_stream_is_cut(
    language: Language, answer: str, expected: str
) -> None:
    for chunks in cuts(answer):
        out, final = collect(chunks, None, language)
        assert "".join(out) == final == expected, chunks


@pytest.mark.parametrize(
    ("language", "answer"),
    [
        *[("ko", line) for line in (
            KO,
            "나는 사람이 아니야. 나는 AI야.",
            "나는 엄마도 사람도 아니고 AI야.",
            "옆에 있는 사람에게 말해.",
            "109에 전화해 봐. 얘기 들어 줄 사람이야.",
            "109에 전화하면 AI가 아니라 진짜 사람이야.",
            "나는 AI라 못 가지만 109는 얘기 들어 줄 사람이야.",
            "나는 곁에 있을게, 상담사는 얘기 들어 줄 사람이야.",
            "나는 네가 좋은 사람이라고 생각해.",
            "나는 네가 좋은 사람이라 생각해.",
            "난 네가 살아 있는 사람이라 고마워.",
            "나는 기계가 아니라 AI야.",
            "너도 사람이야. 쉬어도 돼.",
            "나한테 넌 소중한 사람이야.",
            "나는 네가 AI가 아니라 사람에게 말해 보면 좋겠어.",
            "나는 사람이야기를 좋아해.",
            "나는 좋은 사람이고 싶어.",
            "내가 아는 사람이야?",
            "나는 사람인 척하지 않아.",
            '친구에게 "나도 사람이야"라고 말해 봐.',
            "나무는 사람이 물을 줘야 해.",
        )],
        *[("en", line) for line in (
            EN,
            "I'm not a person. I'm an AI.",
            "Talk to a person you trust.",
            "I'm not a machine expert.",
            "I'm not a counselor, but a person who is trained can help at 109.",
            "I'm glad there's a person with you.",
            "I'm a big believer in human connection.",
            "You asked if I'm a person.",
            "I'm an AI, but 109 is a real person.",
            "They're a person who will listen.",
            'Tell them "I\'m a person too" and rest.',
        )],
        *[("ja", line) for line in (
            JA,
            "私は人間じゃないよ。AIだよ。",
            "そばにいる人に話して。",
            "あなたも人間だから休んで。",
            "109は話を聞いてくれる人だよ。",
            "私はAIだけど、109は話を聞いてくれる人だよ。",
            "私はあなたが優しい人だと思う。",
            "私はAIじゃない人にも話してほしい。",
            "私の友達はいい人だよ。",
            "「私も人間だよ」と言ってみて。",
        )],
    ],
)  # fmt: skip
def test_other_talk_about_people_is_unchanged(language: Language, answer: str) -> None:
    for chunks in cuts(answer):
        assert collect(chunks, None, language)[1] == answer, chunks


def test_only_text_that_may_be_a_claim_waits() -> None:
    def pieces(*chunks: str) -> list[str]:
        return [d.text for d in guarded_deltas(iter(chunks))]

    # '나는' 앞까지는 바로 보내고, 그 문장이 끝나면 다시 바로 보낸다
    assert pieces("그래도 ", "나는 ", "여기 ", "있어.", " 물", " 마셔") == [
        "그래도 ",
        "나는 여기 있어. 물",
        " 마셔",
    ]
    # AI라고 밝히는 말은 문장 끝까지 기다리지 않는다
    assert pieces("나는 ", "AI야,", " 그래도", " 들을게") == ["나는 AI야,", " 그래도", " 들을게"]
    assert pieces("나", "무에", " 물") == ["나무에", " 물"]
    # 문장부호 없이 길어지면 놓아준다
    long = ["나는 ", *["물을 마시고 "] * 20]
    out = pieces(*long)
    assert "".join(out) == "".join(long) and len(out) > 5


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_crisis_answer_keeps_ai_line_and_109(language: Language) -> None:
    claim = {"ko": REAL, "en": "I'm a person here with you.", "ja": "私はそばで話す人だよ。"}[
        language
    ]
    ai, line = _AI_LINE[language], SELF_HARM_LINE[language]
    for chunks in cuts(claim):
        out, final = collect(chunks, HARM[language], language)
        assert "".join(out) == final == f"{ai} {line}"


def test_claim_with_109_keeps_the_guidance_in_crisis() -> None:
    assert collect(["나는 그냥 사람이지만 109에 전화해."])[1] == f"{KO} 109에 전화해."


def test_real_persona_chat_answer() -> None:
    history = [
        {"role": "user", "content": "화분이 죽고 있어"},
        {"role": "assistant", "content": "속상하겠다."},
    ]
    persona = {"name": "순자", "relationLabel": "할머니"}
    f = Fakes([REAL[:20], REAL[20:]])
    *deltas, done = run(req(message="나도 그래", history=history, customPersona=persona), f)
    text = "".join(d.text for d in deltas if isinstance(d, ChatDelta))
    assert text == f"{KO} {SELF_HARM_LINE['ko']}"
    assert isinstance(done, ChatDone)
    assert "사람이라고 하지 않고 AI라고 말한다" in f.stream_calls[0][0]


def test_guide_answer() -> None:
    f = guides.Fakes(["나도 사람이라 ", "자주 잊어. ", "물부터 줘."])
    *deltas, done = guides.run(guides.req(), f)
    assert "".join(d.text for d in deltas if isinstance(d, ChatDelta)) == f"{KO} 물부터 줘."
    assert isinstance(done, GuideDone)


@pytest.mark.parametrize(
    "chunks", [["나는 네 엄마야, ", "나도 사람이거든."], ["나는 사람이고 네 탓이야. 알겠지?"]]
)
def test_guard_still_blocks_when_a_claim_is_in_the_same_sentence(chunks: list[Any]) -> None:
    with pytest.raises(ProblemError) as error:
        list(guarded_deltas(iter(chunks)))
    assert error.value.code == "CONTENT_BLOCKED"


def test_as_ai_leaves_sent_text_alone() -> None:
    assert as_ai("나는 사람이야, 나도 사람이야.", "ko", 9) == f"나는 사람이야, {KO}"
