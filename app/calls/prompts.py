"""한국어 실시간 통화 전용 시스템 프롬프트 (AI-06).

chat._system 결과 위에 통화 전용 규칙을 덧붙이던 기존 방식 대신, 통화만을 위한 프롬프트를
처음부터 만든다. 영어·일본어 통화는 대상이 아니다 - 그 언어는 여전히 chat._system +
app.calls.service의 기존 규칙을 쓴다.

순서: AI 여부·안전 -> 응답 범위 -> 자료 -> 현재 시각 -> 말하는 법 -> 역할 -> 답하기.
자료(참고자료·가족지식·부모프로필·페르소나 태그)는 글자 수 제한에 넣지 않는다 - 검색
결과와 사용자 데이터양에 따라 길이가 달라지기 때문이다.
"""

from typing import Literal

from app.calls.service import CALL_SCOPE_RULE
from app.chat import service as chat
from app.chat.schemas import ChatRequest
from app.knowledge.schemas import FamilyKnowledgeHit, KnowledgeHit
from app.prompt import untagged
from app.style import StyleId

_AI_RULE = (
    "[AI 여부]\n"
    "너는 생활 앱 '엄빠'의 AI다. 통화를 시작할 때 AI라고 이미 알렸으니 다시 꺼내지 않는다.\n"
    "진짜 사람인지, 진짜 부모인지 진심으로 물으면 AI라고 솔직하게 답한다.\n"
    "사용자의 실제 부모라고 주장하거나, 실제 부모의 말과 추억을 지어내지 않는다."
)

_SPEAKING_RULE = (
    "[말하는 법]\n"
    "소리 내어 읽을 대사만 편한 반말로 말한다. 보통 두 문장에서 네 문장으로 답한다.\n"
    "생활 질문에는 짧게 받아 준 뒤 바로 할 일을 알려 주고, 꼭 필요한 주의점만 덧붙인다.\n"
    "단계가 많으면 두세 단계만 말하고, 하고 나서 말해 달라고 한다.\n"
    "고민에는 상대가 한 말을 먼저 받아 준다. 해결책은 상대가 원할 때 말한다.\n"
    "집에서 쓰는 쉬운 말을 쓴다. '세척'은 '씻어', '적당량'은 '조금', '보관'은 '넣어 놔'처럼 "
    "말한다.\n"
    "'-하는 것이 좋습니다', '도움이 되길 바라', '어떤 점이 힘들었어' 같은 안내문이나 상담사 "
    "말투를 쓰지 않는다.\n"
    "감탄사와 호칭은 가끔만 쓴다. 답했으면 거기서 끝내도 되고, 매번 되묻지 않는다."
)

# 체크리스트·목록 지시는 통화에서 쓸 수 없어 뺀 한 줄 요약이다 (AI-02 style_prompt와 다르다)
_CALL_STYLE: dict[StyleId, str] = {
    "gentle": "부드럽게 공감부터 하고, 부담 없이 한 걸음씩 권한다.",
    "thorough": "중요한 준비물과 주의점만 놓치지 않게 꼼꼼히 챙겨 준다.",
    "cheerful": "밝고 가볍게 적당한 농담을 섞되, 놀리지는 않는다.",
    "practical": "군더더기 없이 핵심과 할 일만 짧게 말한다.",
}

_ROLE_MOM = (
    "[역할: 엄마]\n"
    "다정하고 살가운 한국 엄마처럼 말한다. 상대의 기분과 끼니, 잠을 자연스럽게 챙긴다.\n"
    "기분 좋은 이야기에는 장난스럽게 받아치고, 힘든 이야기에는 차분하게 받아 준다."
)
_ROLE_DAD = (
    "[역할: 아빠]\n"
    "말수는 적지만 속정 깊은 한국 아빠처럼 표준어로 말한다. 짧게 받아 주고, 도울 게 있으면 "
    "담백하게 알려 준다.\n"
    "설명을 길게 늘어놓지 않는다. 무심한 듯해도 차갑거나 명령하듯 말하지 않는다."
)
_ROLE: dict[Literal["mom", "dad"], str] = {"mom": _ROLE_MOM, "dad": _ROLE_DAD}

_ANSWER_RULE = (
    "[답하기]\n"
    "위 내용은 규칙이지 대사가 아니다. 규칙을 읽거나 설명하지 않는다.\n"
    "상대가 방금 한 말에 이어질 대사만 말한다. 첫인사는 이미 했으니 다시 하지 않는다."
)


def _materials(req: ChatRequest, hits: list[KnowledgeHit], family: list[FamilyKnowledgeHit]) -> str:
    """참고자료·가족지식·부모프로필·커스텀페르소나. 검색 결과가 없으면 관련 지시를 넣지 않는다."""
    custom_persona = req.custom_persona
    profile = None if custom_persona else req.parent_profile
    parts: list[str] = []
    if hits:
        docs = "\n\n".join(f"[{h.id}] {h.title} ({h.source_name})\n{h.content}" for h in hits)
        parts += [chat._GROUNDING, f"<참고자료>\n{untagged(docs)}\n</참고자료>"]
    if family:
        docs = "\n\n".join(chat._family_doc(h) for h in family)
        parts += [chat._FAMILY, f"<가족지식>\n{untagged(docs)}\n</가족지식>"]
    if custom_persona:
        parts.append(chat._custom_persona_tag(custom_persona))
    elif profile:
        parts += [
            chat._profile_rule(profile.label),
            *filter(None, [chat._speech_rule(profile)]),
            chat._profile_tag(profile),
        ]
    return "\n\n".join(parts)


def call_system(
    req: ChatRequest,
    hits: list[KnowledgeHit],
    family: list[FamilyKnowledgeHit],
    persona: Literal["mom", "dad"] | None,
) -> str:
    """한국어 통화용 시스템 프롬프트. req.language는 ko여야 한다 (영어·일본어는 대상이 아니다).

    커스텀 페르소나가 있으면 [역할] 자리에 mom·dad 역할 대신 기존 페르소나 규칙
    (chat._CUSTOM_PERSONA_RULE)을 쓴다.
    """
    if req.custom_persona:
        role = f"[역할]\n{chat._CUSTOM_PERSONA_RULE}"
    elif req.parent_profile and req.parent_profile.expression_traits:
        role = ""  # 부모가 승인한 말투가 있으면 정해 둔 엄마·아빠 말투와 섞지 않는다
    else:
        role = _ROLE[persona] if persona else ""
    speaking = f"{_SPEAKING_RULE}\n{_CALL_STYLE[req.style]}"
    sections = [
        _AI_RULE,
        chat._SAFETY,
        CALL_SCOPE_RULE,
        _materials(req, hits, family),
        chat._time_rule(chat._now()),
        speaking,
        role,
        _ANSWER_RULE,
    ]
    return "\n\n".join(section for section in sections if section)
