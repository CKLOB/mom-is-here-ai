"""시작 인사(또는 어떤 답)가 재생되는 중에 들어온 전사를 사용자 말로 잘못 처리하지
않는지 (#289). is_echo는 8자 미만 전사를 보지 않아 짧은 인사말 일부가 그대로 사용자
말처럼 처리되는 문제가 있었다.
"""

from typing import Any, cast

import pytest

from app.calls.schemas import CallContext
from app.calls.service import (
    _FIRST_LINE_CHECK_IN_KO,
    _FIRST_LINE_KO,
    _NO_REPEAT_GREETING_KO,
    Call,
    CallDeps,
    intro,
    is_echo,
)
from app.calls.ticket import CallTicket
from app.chat.schemas import CustomPersona
from app.language import Language
from tests.calls.test_service import FakeSocket
from tests.calls.test_turn_end import talk

# 기본 인사말("AI 통화라는 것만 짧게 알려줄게. 여보세요? …!")의 일부. 공백·부호를 빼면
# 6자라 8자 미만("아직 안 잤어?"도 5자로 같은 부류다)
GREETING_ECHO = "짧게 알려줄게"


def _call_right_after_greeting(greeting: str) -> Call:
    """인사말을 방금 다 들려준 통화. 재생이 막 끝난 시점(playing_until == 0.0, 창 안)으로
    둔다."""
    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=cast(Any, None),
        reply=cast(Any, None),
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
    )
    ticket = CallTicket(sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko")
    call = Call(cast(Any, FakeSocket()), CallContext(style="gentle"), ticket, deps, 60)
    call.spoken.append(greeting)
    return call


@pytest.mark.parametrize("line", _FIRST_LINE_KO["mom"] + _FIRST_LINE_KO["dad"])
def test_every_new_mom_and_dad_greeting_line_is_recognized_as_an_echo(line: str) -> None:
    """8자 미만인 줄은 _narrow_echo가, 8자 이상인 줄은 (production에서 _echo_window로
    감싸는) is_echo가 잡는다(#289) - 길이로 책임이 나뉜다."""
    greeting = f"AI 통화라는 것만 짧게 알려줄게. {line}"
    call = _call_right_after_greeting(greeting)
    assert call._narrow_echo(line, began=0.0) or is_echo(line, greeting, "ko")


@pytest.mark.parametrize("fragment", ["엄마야", "아빠야", "말해 봐"])
def test_a_short_fragment_of_the_greeting_is_also_recognized_as_an_echo(fragment: str) -> None:
    """특히 "엄마야", "말해 봐"만 돌아와도(STT가 나머지를 놓쳐도) 에코로 본다."""
    all_lines = " ".join(_FIRST_LINE_KO["mom"] + _FIRST_LINE_KO["dad"])
    call = _call_right_after_greeting(f"AI 통화라는 것만 짧게 알려줄게. {all_lines}")
    assert call._narrow_echo(fragment, began=0.0) is True


@pytest.mark.parametrize("persona", ["mom", "dad"])
def test_check_in_greeting_line_is_also_recognized_as_an_echo(persona: str) -> None:
    line = _FIRST_LINE_CHECK_IN_KO[persona]
    call = _call_right_after_greeting(f"AI 통화라는 것만 짧게 알려줄게. {line}")
    assert call._narrow_echo(line, began=0.0) is True


@pytest.mark.parametrize("language", ["en", "ja"])
def test_default_en_ja_greeting_is_recognized_as_an_echo(language: Language) -> None:
    """영어·일본어 기본 인사는 길어 is_echo의 길이 하한을 이미 넘으므로(#289), 좁은 창을 쓰는
    _narrow_echo가 아니라 is_echo·ECHO_SECONDS 쪽이 그대로 처리한다."""
    greeting = intro(persona=None, custom_relation=None, custom_voice=False, language=language)
    assert is_echo(greeting, greeting, language) is True


def test_greeting_echo_during_playback_is_not_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """인사말 재생 중(greeting_seconds=2.0) 0.8초에 짧은 에코가 확정 전사로만(부분 전사 없이)
    온다. 사용자가 말한 적이 없으니 답을 만들면 안 된다."""
    result = talk(monkeypatch, script=[(0.8, GREETING_ECHO)], verdicts=None, greeting_seconds=2.0)
    assert result.answered == []


def test_greeting_echo_right_after_playback_ends_is_also_not_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """재생이 막 끝난 직후(0.3초 뒤)에 와도 짧은 에코는 버린다."""
    result = talk(monkeypatch, script=[(2.3, GREETING_ECHO)], verdicts=None, greeting_seconds=2.0)
    assert result.answered == []


def test_real_reply_that_clearly_started_after_playback_ends_is_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """부분 전사가 실제로 시작 시각을 알려주면(_began이 추정이 아니라 실측), 재생이 끝난 뒤
    시작된 말은 인사말과 안 겹쳐도 살린다."""
    result = talk(
        monkeypatch,
        script=[(2.3, "…나"), (2.6, "나 오늘 힘들었어")],
        verdicts=None,
        greeting_seconds=2.0,
    )
    assert [text for _, text in result.answered] == ["나 오늘 힘들었어"]


@pytest.mark.parametrize("barge_in", [False, True])
def test_greeting_echo_is_dropped_regardless_of_barge_in(
    monkeypatch: pytest.MonkeyPatch, barge_in: bool
) -> None:
    """이 체크는 CALL_BARGE_IN 값과 상관없이 끼어들기 판단보다 먼저 적용된다(#289)."""
    result = talk(
        monkeypatch,
        script=[(0.8, GREETING_ECHO)],
        verdicts=None,
        greeting_seconds=2.0,
        barge_in=barge_in,
    )
    assert result.answered == []


def test_urgent_speech_during_greeting_is_never_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """위급한 말은 인사말 재생 중이어도 절대 버리지 않는다."""
    result = talk(
        monkeypatch, script=[(0.8, "살려줘 불이 났어")], verdicts=None, greeting_seconds=2.0
    )
    assert result.answered != []


def _prompt_tail(persona: Any = None, language: Language = "ko", custom: bool = False) -> str:
    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=cast(Any, None),
        reply=cast(Any, None),
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
    )
    ctx = CallContext(
        style="gentle",
        custom_persona=CustomPersona(name="해피", relation_label="엄마") if custom else None,
    )
    ticket = CallTicket(
        sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language=language, persona=persona
    )
    return Call(cast(Any, FakeSocket()), ctx, ticket, deps, 60).prompt_tail


@pytest.mark.parametrize("persona", ["mom", "dad"])
def test_built_in_mom_and_dad_prompt_tail_tells_model_not_to_repeat_the_greeting(
    persona: str,
) -> None:
    assert _NO_REPEAT_GREETING_KO in _prompt_tail(persona=persona)


def test_custom_persona_prompt_tail_does_not_mention_not_repeating_the_greeting() -> None:
    assert _NO_REPEAT_GREETING_KO not in _prompt_tail(persona="mom", custom=True)


def test_default_voice_prompt_tail_does_not_mention_not_repeating_the_greeting() -> None:
    """persona가 없는 기본 합성 음성은 _FIRST_LINE_KO의 새 짧은 첫마디를 쓰지 않는다."""
    assert _NO_REPEAT_GREETING_KO not in _prompt_tail(persona=None)


def test_english_call_prompt_tail_does_not_mention_not_repeating_the_greeting() -> None:
    assert _NO_REPEAT_GREETING_KO not in _prompt_tail(persona="mom", language="en")
