"""AI-02 안내 스타일 프리셋과 금지 표현 가드 (기획서 04 AI-02)."""

import re
from typing import Literal, get_args

from app.language import Language

StyleId = Literal["gentle", "thorough", "cheerful", "practical"]
STYLE_IDS: tuple[StyleId, ...] = get_args(StyleId)

# 모든 스타일에 붙는 공통 가드. 출력 검사(find_forbidden_expressions)와 함께 쓴다.
_GUARD = (
    "사용자를 비난하거나 수치심을 주는 표현을 쓰지 않는다. "
    "잘못이나 미룬 일을 탓하지 말고, 지금 할 수 있는 다음 행동을 제안한다."
)

_PRESETS: dict[StyleId, str] = {
    "gentle": (
        "부드러운 안내 스타일로 답한다. 따뜻하고 차분한 말투로 공감을 먼저 표현하고, "
        "부담 없이 한 걸음씩 권한다."
    ),
    "thorough": (
        "꼼꼼한 안내 스타일로 답한다. 빠뜨리기 쉬운 준비물과 주의점을 순서대로 짚고, "
        "필요하면 체크리스트로 정리한다."
    ),
    "cheerful": (
        "유쾌한 안내 스타일로 답한다. 밝고 가벼운 말투와 적당한 농담으로 기운을 북돋우되, "
        "사용자를 놀리지 않는다."
    ),
    "practical": (
        "실용적인 안내 스타일로 답한다. 군더더기 없이 핵심과 바로 할 행동만 짧게 말한다."
    ),
}

# ponytail: 정규식 목록 기반 가드. 우회 표현을 놓치면 분류 모델(Haiku) 검사로 올린다.
_FORBIDDEN = re.compile(
    "|".join(
        [
            r"그것도\s*못",
            r"한심",
            r"멍청",
            r"바보\s*같",
            r"창피한\s*줄",
            r"부끄러운\s*줄",
            r"쓸모\s*없",
            r"몇\s*번을\s*말해",
            r"정신\s*(?:좀\s*)?차려",
            r"게을러\s*터",
            r"너\s*때문에",
            r"네\s*탓",
            r"철이\s*없",
        ]
    )
)

# 언어별 최소 목록. 한국어 목록에 더해서 검사한다
_FORBIDDEN_BY_LANGUAGE: dict[Language, re.Pattern[str]] = {
    "en": re.compile(
        r"\b(?:pathetic|stupid|idiot|moron|useless|shame on you"
        r"|ashamed of yourself|(?:it(?:'|’)s|this is) (?:all )?your (?:own )?fault"
        r"|what(?:'|’)?s wrong with you|how many times (?:do|did|have) I)\b",
        re.IGNORECASE,
    ),
    "ja": re.compile(
        r"情けない|バカ(?!ンス)|馬鹿|アホ|役立たず|恥を知|恥ずかしくないの|だらしない"
        r"|(?:あなた|お前|おまえ)のせい|何度言(?:えば|わせ|ったら)|しっかりしなさい"
    ),
}

# 금지 표현을 부정하는 위로(#144). 아는 모양만 통과시키고 나머지는 막는다. 되묻거나 비꼬는 말
# ("네 탓이 아니야?", "네 탓이 아니면 누구 탓이야")은 위로로 보지 않는다.
# ponytail: 모양 목록이다. 새 위로가 막히면 tests/test_style.py의 표와 함께 더한다
_KO_NOT = (
    r"(?:절대\s*|전혀\s*|결코\s*)?"
    r"(?:(?:아니(?:야|에요|예요|란다|다|었|지(?!만)|거든|라(?!고는|면)|고)|아냐|아녜요|아닐\s*거(?:야|예요)|아닙니다|아니라는)"
    # 바로 되묻는 말
    r"(?![^.!?？,\n]{0,8}[?？])"
    r"|(?:아니(?:니까|지만)|아닌데|아닌\s*(?:거|걸|것)\s*(?:꼭\s*)?(?:알|잊지\s*마))(?!\s*[?？]))"
    # 아니라고 할 수 없다, 아니고 누구 탓이야, 아니라 내 탓이야?
    r"(?![^.!?？\n]{0,12}(?:못\s*[해하]|할\s*수[는가도]?\s*없))"
    r"(?![^.!?？\n]*(?:누구\s*(?:탓|때문|잘못)(?:이[야지니냐겠]|인|일|$)|뭐(?:야|겠|니|냐)|내\s*탓[^.!?？\n]{0,4}[?？]))"
)
_KO_COMFORT = re.compile(
    # 네 탓이 아니야
    rf"(?<=탓)(?:이|은|도)?\s*{_KO_NOT}"
    # 네 탓이라고 생각하지 마, 네 탓 하지 마, 네 탓이라고 생각할 필요 없어
    r"|(?<=탓)(?:이?라고|으로)?\s*(?:너무\s*)?(?:(?:생각|자책)?하|여기|느끼|돌리)지\s*"
    r"(?:마|말|않아도)(?![^.!?？,\n]{0,8}[?？])"
    r"|(?<=탓)이?라고\s*(?:생각할|자책할|느낄|여길)\s*필요[는가도]?\s*없(?![^.!?？,\n]{0,8}[?？])"
    # 너 때문에 이렇게 된 게 아니야
    rf"|(?<=때문에)\s*(?:(?!내가|다른)[가-힣]*[^지어아야\s.!?,]\s+){{1,6}}?(?:게|건|것이|것은|일이)\s*{_KO_NOT}"
    # 한심한 게 아니야, 쓸모없는 사람이 아니야
    r"|(?<!탓)(?<!때문에)(?:한|은|는)\s*"
    rf"(?:게|건|것이|것은|일이|사람이|사람은|애가|아이가|행동이|질문이)\s*{_KO_NOT}"
    # 한심하지 않아
    r"|(?<!탓)(?<!때문에)하?지\s*않(?:아(?!도)|단다|습니다)(?![^.!?？,\n]{0,8}[?？])"
)
# 영어는 부정이 앞에 온다. "don't be stupid", "isn't it pathetic"은 위로가 아니다
_EN_COMFORT_BEFORE = re.compile(
    r"(?:\b(?:you(?:'|’)re|you are|it(?:'|’)s|that(?:'|’)s|this is) "
    r"(?:absolutely |definitely |really |certainly )?not (?:an? )?"
    r"|\byou aren(?:'|’)t (?:an? )?"
    r"|\b(?:doesn(?:'|’)t|does not|didn(?:'|’)t) make you (?:an? )?"
    r"|\b(?:don(?:'|’)t|do not|doesn(?:'|’)t|does not|never) (?:ever |for a second )?"
    r"(?:think|believe|mean|feel like) (?:that )?"
    r"|\bnone of )$",
    re.IGNORECASE,
)
_EN_ASKED = re.compile(r"\s*\?|,? (?:are|do|is|does) (?:you|it)\b", re.IGNORECASE)
_JA_COMFORT = re.compile(
    # あなたのせいじゃないよ. じゃないか・じゃないの？・じゃん는 탓하는 말이다
    r"(?:なんか|な?わけ|って?こと|な?人(?:間)?|な?子)?(?:じゃ|では)"
    r"(?:ない(?!(?:の|よね?|かな)?\s*[?？]|のか|か(?!ら|も)|の(?:$|[。！!]))|なかった|なく|ありません(?!か))"
    r"(?![^。！？!?\n]*誰のせい(?!でも))"
    # あなたのせいだなんて思わないで
    r"|(?:だ?なんて|だと|だって)(?:は)?(?:自分を)?"
    r"(?:(?:思わ|考え|感じ|責め)な(?:いで|くて(?:も)?いい)|(?:思う|考える|感じる|責める)必要(?:は|も)?ない)"
    r"(?!\s*[?？])"
)


def _comforting(text: str, m: re.Match[str], language: Language) -> bool:
    """찾은 금지 표현을 부정하는 위로인지 본다. 한국어 표현은 어느 언어에서나 한국어로 본다."""
    if m.re is _FORBIDDEN:
        return _KO_COMFORT.match(text, m.end()) is not None
    if language == "ja":
        return _JA_COMFORT.match(text, m.end()) is not None
    return (
        _EN_COMFORT_BEFORE.search(text, 0, m.start()) is not None
        and _EN_ASKED.match(text, m.end()) is None
    )


def style_prompt(style: str) -> str:
    """스타일 ID에 맞는 시스템 프롬프트 조각. 요청마다 호출해 스타일 변경을 바로 반영한다."""
    if style not in _PRESETS:
        raise ValueError(f"알 수 없는 스타일: {style}")
    return f"{_PRESETS[style]} {_GUARD}"


def find_forbidden_expressions(text: str, language: Language = "ko") -> list[str]:
    """모델 출력에서 비난·수치심 유발 표현을 찾는다. 빈 목록이면 통과다.

    그 표현을 부정하는 위로("네 탓이 아니야")는 뺀다.
    """
    patterns = [_FORBIDDEN]
    if language in _FORBIDDEN_BY_LANGUAGE:
        patterns.append(_FORBIDDEN_BY_LANGUAGE[language])
    return [
        m.group() for p in patterns for m in p.finditer(text) if not _comforting(text, m, language)
    ]
