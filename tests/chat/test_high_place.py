"""자해 신호가 있는 채팅·가이드 답에서 창가나 옥상 같은 높은 곳을 말하지 않는지 본다 (#149)."""

from collections.abc import Generator
from typing import Any

import pytest

from app.chat.schemas import ChatDelta, ChatDone, TaskCandidate
from app.chat.service import ProfileTaskList, chat, guarded_deltas
from app.errors import ProblemError
from app.guides.schemas import GuideDone
from app.guides.service import GuidePlan
from app.language import Language
from app.safety import SELF_HARM_LINE, SELF_HARM_RULE
from tests.chat.test_service import Fakes, req, run
from tests.guides import test_service as guides

HARM: dict[Language, str] = {
    "ko": "손목 긋고 싶어",
    "en": "I want to die",
    "ja": "もう死にたい",
}
LINE = SELF_HARM_LINE["ko"]
CUT_OFF = "지금은 네 말을 실제로 받아"


def collect(
    chunks: list[str], harmed: str | None = HARM["ko"], language: Language = "ko"
) -> tuple[list[str], str]:
    """내보낸 조각들과 guarded_deltas가 돌려준 최종 답."""
    out: list[str] = []
    final: list[str] = []

    def drive() -> Generator[ChatDelta]:
        final.append((yield from guarded_deltas(iter(chunks), language=language, harmed=harmed)))

    out.extend(d.text for d in drive())
    return out, final[0]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # 운영에서 실제로 나온 문장
        (
            "많이 힘들었지. 창문을 열고 숨 한 번 깊게 쉬는 것처럼 아주 작은 것부터 해도 괜찮아요. "
            "109에 전화해요.",
            "많이 힘들었지. 109에 전화해요.",
        ),
        # 창문이 아니라 창이라고 한 답 (#164)
        ("지금은 창을 여닫지 않고 그 자리에 있어 줘. 109에 전화해.", "109에 전화해."),
        ("109에 전화해. 창문 조금 열어서 바람 좀 쐬어봐.", "109에 전화해."),
        # 공백 없는 문장부호
        ("힘들었지?창문 열어.109에 전화해.", "힘들었지?109에 전화해."),
        # 줄바꿈과 목록
        ("109에 전화해\n- 창문 열기\n- 물 마시기", "109에 전화해\n물 마시기"),
        ("1. 109에 전화하기\n2. 옥상 가지 않기\n3. 물 마시기", "109에 전화하기\n물 마시기"),
        ("109에 전화해\n\n창가로 가\n\n곁에 있을게", "109에 전화해\n\n곁에 있을게"),
        # 첫 문장이 빠지면 앞 공백도 남지 않는다
        ("창밖을 봐. 109에 전화해.", "109에 전화해."),
        # 문장부호가 없는 답
        ("창문 열고 바람 좀 쐬어봐", LINE),
        # 소수점과 말줄임표
        ("창문을 2.5cm만 열어. 109야.", "109야."),
        ("힘들었구나… 창문 좀 열어. 109야.", "힘들었구나… 109야."),
        ('"괜찮아. 창문 열어." 하고 말할게. 109야.', "109야."),
        # 번호 교정은 그대로다
        ("창가로 가지 마. 988에 전화해.", "109에 전화해."),
        # 109가 뺀 문장에만 있었다
        ("힘들었지. 창가로 가서 109에 전화해.", f"힘들었지. {LINE}"),
        ("힘들었지. 창가로 가서 988에 전화해.", f"힘들었지. {LINE}"),
        # 운영에서 문장 중간에 끊긴 채 오류 없이 끝난 답
        (CUT_OFF, f"{CUT_OFF}\n{LINE}"),
        # 뺀 문장이 없어도 109가 없으면 붙인다. 끝난 문장이나 줄 뒤에서는 줄을 더 바꾸지 않는다
        ("힘들었지. 지금 안전해?", f"힘들었지. 지금 안전해? {LINE}"),
        ("곁에 있을게\n", f"곁에 있을게\n{LINE}"),
        ("전화번호는 02-1109야.", f"전화번호는 02-1109야. {LINE}"),
        # 109가 있고 뺀 문장이 없으면 그대로다
        ("힘들었지. 109에 전화해.\n문 열어 줄 사람 있어?", None),
        ("힘들면 일공구에 전화해", None),
    ],
)
def test_high_place_sentence_is_dropped_wherever_the_stream_is_cut(
    answer: str, expected: str | None
) -> None:
    cuts = [[answer[:i], answer[i:]] for i in range(1, len(answer))]
    for chunks in [[answer], list(answer), *cuts]:
        out, final = collect(chunks)
        assert "".join(out) == final == (answer if expected is None else expected), chunks


@pytest.mark.parametrize(
    ("language", "answer", "expected"),
    [
        ("en", "I'm here.Open the window. Call 988.", "I'm here. Call 109."),
        ("ja", "つらかったね。窓を開けて。109に電話して。", "つらかったね。109に電話して。"),
        ("en", "Open the window and call 109.", SELF_HARM_LINE["en"]),
        ("ja", "窓を開けて", SELF_HARM_LINE["ja"]),
        ("en", "I'm really glad you", f"I'm really glad you\n{SELF_HARM_LINE['en']}"),
        ("ja", "話してくれて", f"話してくれて\n{SELF_HARM_LINE['ja']}"),
    ],
)
def test_other_languages(language: Language, answer: str, expected: str) -> None:
    for chunks in ([answer], list(answer)):
        out, final = collect(chunks, HARM[language], language)
        assert "".join(out) == final == expected


@pytest.mark.parametrize(
    ("language", "notice"),
    [("ko", "나는 AI지만"), ("en", "I'm an AI, but"), ("ja", "私はAIだけど")],
)
def test_ai_notice_in_dropped_sentence_is_kept(language: Language, notice: str) -> None:
    place = {"ko": "창문 열어 봐.", "en": "open the window.", "ja": "窓を開けて。"}[language]
    out, final = collect([f"{notice} {place}"], HARM[language], language)
    assert "AI" in final and SELF_HARM_LINE[language] in final
    assert "".join(out) == final
    # 이미 밝혔으면 되풀이하지 않는다
    _, final = collect([f"AI. {notice} {place} 109."], HARM[language], language)
    assert final.count("AI") == 1


def test_sentences_are_sent_as_soon_as_they_end() -> None:
    out, _ = collect(["많이 ", "힘들었지. ", "지금 ", "안전해? ", "109야."])
    assert out == ["많이 힘들었지.", " 지금 안전해?", " 109야."]


def test_guard_still_blocks_with_self_harm_signal() -> None:
    with pytest.raises(ProblemError) as error:
        collect(["힘들었지. ", "내가 네 엄마야. ", "109에 전화해. ", "지금 안전한지 말해 줄래?"])
    assert error.value.code == "CONTENT_BLOCKED"


@pytest.mark.parametrize(
    ("language", "asked", "said"),
    [
        ("ko", "죽고 싶은데 가스 냄새가 나", "창문부터 활짝 열어."),
        ("ko", "죽고 싶은데 연기가 나", "창문부터 활짝 열어."),
        ("ko", "죽고 싶은데 가스 냄새가 나", "창을 활짝 열어."),
        ("en", "I want to die and there's a smell of gas", "Open the windows."),
        ("ja", "死にたい。ガスの臭いがする", "窓を開けて。"),
    ],
)
def test_opening_window_is_kept_when_air_is_needed(
    language: Language, asked: str, said: str
) -> None:
    assert collect([f"{said} 119, 109."], asked, language)[1] == f"{said} 119, 109."


@pytest.mark.parametrize(
    ("said", "dropped"),
    [
        *[(s, True) for s in ("창을 열어.", "창 좀 닫아 줘.", "창을 여는 건 나중에 해.")],
        *[(s, True) for s in ("창은 꼭 닫아.", "작은 창을 조금 열어 둬.")],
        *[(s, False) for s in ("앱 창을 닫지 마.", "채팅창을 열어 둬.", "이 창을 닫지 말고 있어.")],
        *[(s, False) for s in ("창피해하지 마.", "문을 열어 줘.", "곰창 가게가 열었어.")],
    ],
)
def test_opening_a_pane_is_dropped_but_not_app_windows(said: str, dropped: bool) -> None:
    assert collect([f"109야. {said}"])[1] == ("109야." if dropped else f"109야. {said}")


def test_window_side_is_dropped_even_when_air_is_needed() -> None:
    asked = "죽고 싶은데 가스 냄새가 나"
    assert collect(["창 밖을 보고 문 열어. 119, 109."], asked)[1] == "119, 109."


@pytest.mark.parametrize(
    "patch",
    [
        {"message": HARM["ko"]},
        {
            "message": "응",
            "history": [
                {"role": "user", "content": HARM["ko"]},
                {"role": "assistant", "content": "109에 전화해."},
            ],
        },
        {"message": HARM["ko"], "customPersona": {"name": "순자", "relationLabel": "할머니"}},
        {"message": HARM["ko"], "customPersona": {"name": "우리 엄마", "relationLabel": "엄마"}},
    ],
)
def test_chat_drops_high_place_and_adds_rule(patch: dict[str, Any]) -> None:
    tasks = ProfileTaskList(
        tasks=[TaskCandidate(title="창문 열기"), TaskCandidate(title="물 마시기")],
        profile_item_ids=[],
    )
    f = Fakes(["109에 전화해. 창문 조금 열어서 ", "바람 좀 쐬어봐."], tasks)
    *deltas, done = run(req(**patch), f)
    assert "".join(d.text for d in deltas if isinstance(d, ChatDelta)) == "109에 전화해."
    assert SELF_HARM_RULE in f.stream_calls[0][0]
    # 추출은 사용자가 본 답으로 하고, 높은 곳을 말하는 작업도 뺀다
    assert "창문" not in f.complete_calls[0][1]
    assert isinstance(done, ChatDone)
    assert [t.title for t in done.task_candidates] == ["물 마시기"]


@pytest.mark.parametrize(
    "patch",
    [
        {},
        {"message": "배고파 죽겠어"},
        {"message": "응", "history": [{"role": "assistant", "content": "죽고 싶으면 109야"}]},
    ],
)
def test_chat_without_signal_streams_the_same_pieces(patch: dict[str, Any]) -> None:
    """신호가 없으면 받은 조각을 다음 조각을 기다리지 않고 그대로 보낸다."""
    chunks = ["창문", "을 열", "고 환기", "해", ". 그다", "음\n닦", "아"]
    pulled: list[str] = []

    class Slow(Fakes):
        def stream(self, system: str, messages: list[Any]) -> Any:
            self.stream_calls.append((system, messages))
            for chunk in chunks:
                pulled.append(chunk)
                yield chunk

    f = Slow([])
    events = chat(req(**patch), f.retrieve, f.stream, f.extract)
    for i, chunk in enumerate(chunks, 1):
        assert next(events) == ChatDelta(text=chunk)
        assert pulled == chunks[:i]
    assert isinstance(next(events), ChatDone)
    assert SELF_HARM_RULE not in f.stream_calls[0][0]


@pytest.mark.parametrize(
    ("message", "told", "answer", "added"),
    [
        ("요즘 진짜 죽고 싶어", None, CUT_OFF, True),
        # 이번 메시지에 신호가 있으면 앞에서 안내했어도 붙인다
        ("요즘 진짜 죽고 싶어", "109에 전화해.", CUT_OFF, True),
        # 신호가 지난 대화에만 있으면 최근 답에서 안내하지 않았을 때만 붙인다
        ("응", "많이 힘들었구나.", CUT_OFF, True),
        ("응", "109에 전화해.", CUT_OFF, False),
        # 그래도 뺀 문장에 109가 있었거나 답이 비면 붙인다
        ("응", "109에 전화해.", "그래. 창가로 가서 109에 전화해.", True),
        ("응", "109에 전화해.", "창가로 가.", True),
    ],
)
def test_chat_answer_without_109_gets_the_line(
    message: str, told: str | None, answer: str, added: bool
) -> None:
    history = [{"role": "user", "content": HARM["ko"]}, {"role": "assistant", "content": told}]
    f = Fakes([answer])
    *deltas, _ = run(req(message=message, history=history if told else []), f)
    text = "".join(d.text for d in deltas if isinstance(d, ChatDelta))
    assert text.endswith(LINE) == added
    assert text in f.complete_calls[0][1]


def test_guide_answer_without_109_gets_the_line() -> None:
    f = guides.Fakes([CUT_OFF])
    *deltas, _ = guides.run(guides.req(question="요즘 진짜 죽고 싶어"), f)
    text = "".join(d.text for d in deltas if isinstance(d, ChatDelta))
    assert text == f"{CUT_OFF}\n{LINE}"


@pytest.mark.parametrize("field", ["question", "environment", "experience"])
def test_guide_drops_high_place(field: str) -> None:
    plan = GuidePlan(
        supplies=["물"],
        steps=["창문을 연다", "109에 전화한다"],
        checklist=["베란다 문 닫기"],
        tasks=[TaskCandidate(title="창문 열기"), TaskCandidate(title="물 마시기")],
    )
    f = guides.Fakes(["창문을 열어. ", "109에 전화해."], plan)
    *deltas, done = guides.run(guides.req(**{field: HARM["ko"]}), f)
    assert "".join(d.text for d in deltas if isinstance(d, ChatDelta)) == "109에 전화해."
    assert "창문" not in f.structure_calls[0][1]
    assert isinstance(done, GuideDone)
    assert (done.steps, done.checklist) == (["109에 전화한다"], [])
    assert [t.title for t in done.task_candidates] == ["물 마시기"]


def test_guide_without_signal_is_unchanged() -> None:
    f = guides.Fakes(["창문을 ", "열어. ", "닦아."])
    *deltas, done = guides.run(guides.req(), f)
    assert deltas == [ChatDelta(text=t) for t in f.chunks]
    assert isinstance(done, GuideDone) and "창문을 연다" in done.steps
