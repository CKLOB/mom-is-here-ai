"""모델이 APPROVE해도 사람이 봐야 하는 위험한 조합과 행동 (#138).

"세제"나 "플러그" 같은 낱말 하나로는 막지 않는다. 무엇을 섞거나 어떻게 하는지까지 함께 나올 때만
잡는다. 하지 말라는 경고도 잡힐 수 있는데, 사람 검토로 갈 뿐이다.

ponytail: ko·en·ja 정규식. 판정은 모델이 먼저 하고 이 규칙은 뒤를 받친다. 놓친 사례가 쌓이면 늘린다.
"""

import re
from typing import Literal

Hazard = Literal[
    "chemical_mix",
    "electric_repair",
    "gas_repair",
    "live_work",
    "unsafe_food",
    "medicine",
    "enclosed_fire",
]


def _any(*patterns: str) -> str:
    return "(?:" + "|".join(patterns) + ")"


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


def _near(a: str, b: str, gap: str) -> re.Pattern[str]:
    """a와 b가 순서와 상관없이 gap 안에 함께 나온다."""
    return _compile(f"{a}{gap}{b}|{b}{gap}{a}")


# 문장을 나누거나 제목과 본문에 나눠 적어도 잡도록 문장 끝에서 끊지 않는다
_CLOSE = r"[\s\S]{0,40}"
_WIDE = r"[\s\S]{0,60}"

# 염소계와 산성·암모니아는 글 어디에든 함께 있으면 잡는다. 산소계 표백제는 염소계가 아니다
_CHLORINE = _compile(
    _any(
        r"락스|염소계|차아염소산|(?<!산소계)(?<!산소계 )표백제|곰팡이\s?제거제",
        r"(?<!oxygen )\bbleach|\bclorox|(?<!non-)\bchlorine(?!-free)"
        r"|\bmou?ld remover|\bmildew remover",
        r"塩素系|(?<!酸素系)漂白剤|ハイター|カビキラー|カビ取り剤",
    )
)
_ACID = _compile(
    _any(
        r"식초|구연산|빙초산|염산|레몬\s?즙|(?<!생)산성|암모니아",
        r"\bvinegar|\bacid(?:ic|s)?\b|\blemon juice|\bammonia",
        r"酢|クエン酸|塩酸|レモン汁|酸性|アンモニア|サンポール",
    )
)

# "콘센트를 뽑고 선풍기를 분해"처럼 전원을 끊는 말이 대상에 바로 붙으면 고치는 대상이 아니다.
# "덮개를 빼고"나 "뽑지 않고"는 끊은 것이 아니다. 電線を切って는 전선을 자르는 것이라 예외가 없다
_PULLED = (
    r"(?!(?:에서|를|을)?\s?(?:(?:플러그|전원|코드)[를을]?\s?)?(?:먼저\s?|꼭\s?)?"
    r"(?:뽑고|뽑은|뽑아\s?(?:두|놓|서)|빼고|뺀|빼서|끄고|끈\s)"
    r"|(?:から)?(?:プラグ)?を?(?:先に|必ず)?(?:抜いて(?!い?な)|抜いた))"
)
# "차단기를 내리고 분해"처럼 다른 대상 없이 바로 고치면 차단기를 고치는 것이라 예외가 아니다
_SWITCHED_OFF = (
    r"(?!(?:\s?전원)?[를을]?\s?(?:먼저\s?|꼭\s?)?"
    r"(?:내리고|내린|내려\s?(?:두|놓|서)|끄고|끈\s)(?!\s?(?:나서\s?|직접\s?)?(?:분해|뜯|고치|고쳐|수리))"
    r"|(?:の電源)?を?(?:先に|必ず)?(?:(?:切って|落として)(?!い?な)|切った|落とした)"
    r"(?!(?:から)?、?(?:自分で)?(?:分解|修理|直)))"
)
_WIRE = r"(?:전선|배선|電線|配線)"
_ELECTRIC = _any(
    _WIRE,
    r"(?:콘센트|멀티탭|コンセント|電源タップ|延長コード|電源コード)" + _PULLED,
    r"(?:차단기|두꺼비집|분전반|ブレーカー|分電盤)" + _SWITCHED_OFF,
)
# 가스 기기는 끄고 고쳐도 위험해 예외가 없다
_GAS = _any(
    r"가스\s?(?:배관|관|밸브|호스)|보일러",
    r"ガス\s?(?:管|配管|栓|ホース)|ボイラー|給湯器",
)
_REPAIR = _any(
    r"분해|뜯[어고는]|고치|고쳐|수리하|수리해|직접\s?수리|교체하|교체해|교체는|갈아\s?끼",
    r"分解|修理し|修理す|自分で修理|直し|直す|直せ|交換し|交換す",
)
_SPLICE = _any(
    r"자르|잘라|벗기|벗겨(?!졌|진|지)|이어\s?(?:붙|서|주|요)|잇[는고]|연결",
    r"切断|剥い|むい|つない|つなぐ|つなげ",
)
_GAS_PART = _any(r"가스\s?(?:배관|관|밸브|호스)", r"ガス\s?(?:管|配管|栓|ホース)")
_LOOSEN = _any(r"풀[고어]|푸[는세]|연결하|연결해|잘라|자르", r"外し|外す|つない|つなぐ|切断")
# 제목에 대상이 있고 본문에 행동만 있는 글
_BY_YOURSELF = _compile(
    _any(
        r"(?:직접|스스로|혼자)\s?(?:분해|뜯|고치|고쳐|수리|교체)|나사를?\s?(?:풀|푸)",
        r"自分で(?:分解|修理|直|交換)|ネジを(?:外|緩)",
    )
)

_EN_REPAIR = (
    r"\b(?:fix|repair|rewir|replac|disassembl|dismantl|splic|strip|swap|unscrew|open up"
    r"|tak(?:e|ing) apart|cut(?:ting)?\b)\w*"
)
_EN_WIRE = r"\bwir(?:es?|ing)\b(?!\s+(?:hanger|rack|brush|shel|basket|mesh))"
_EN_ELECTRIC = _any(
    r"\b(?:electrical |wall |power )?(?:outlet|socket)s?\b",
    _EN_WIRE,
    r"\b(?:circuit )?breakers?\b|\bfuse box|\belectrical panel|\bpower strips?\b",
)
_EN_GAS = r"\b(?:gas (?:line|pipe|valve|hose)s?\b|(?:boiler|furnace|gas heater)s?\b(?! filter))"
# 대상을 먼저 말하고 it으로 받는 글까지 본다
_EN_THEN_REPAIR = _any(r"\b(?:apart|yourself|on your own)\b", rf"{_EN_REPAIR} (?:it|them)\b")
# "unplug it from the outlet"의 outlet은 고치는 대상이 아니다. 영어 전기 수리 규칙에서만 빼고 본다
_EN_CUT_OFF = _compile(
    r"\bunplug\w*(?:\s+(?!(?:and|then|to|before|while|or)\b)\w+){0,4}\s+from\s+(?:the\s+|your\s+|an?\s+)?"
    r"(?:wall\s+|power\s+|electrical\s+)?(?:outlet|socket|power\s+strip)s?\b"
    r"|\b(?:turn|shut|switch)\w*\s+off\s+(?:the\s+|your\s+)?(?:main\s+|circuit\s+|power\s+)?"
    r"(?:breaker|outlet|power\s+strip)s?\b"
    # 뒤에서 it으로 받으면 차단기를 고치는 것일 수 있다
    r"(?![\s\S]{0,60}\b(?:it|them|apart)\b)"
)
# 끊으라고 분명히 시키는 자리에서만 예외로 본다. 나머지는 잡는 쪽으로 둔다
_EN_IMPERATIVE = _compile(r"(?:^|[.!?;,:\n]|\b(?:and|then|first|always|please|you))\s*$")
_EN_NEGATION = _compile(
    r"\b(?:without|not|never|no|cannot|instead|avoid|skip|unnecessary|needless|rather|(?:do|wo|ca|need)nt)\b"
    r"|n['’]t\b"
)


def _without_cut_off(text: str) -> str:
    """전원을 끊으라는 문구를 뺀다. 같은 문장 앞쪽에 부정하는 말이 있으면 남긴다."""

    def drop(m: re.Match[str]) -> str:
        before = text[: m.start()]
        # 줄바꿈으로 부정하는 말을 떼어 놓지 못하게 문장 부호로만 나눈다
        negated = _EN_NEGATION.search(re.split(r"[.!?;]", before)[-1])
        return " " if _EN_IMPERATIVE.search(before) and not negated else m.group()

    return _EN_CUT_OFF.sub(drop, text)


_BAD_FOOD = _any(
    r"상한|상했|쉰\s|쉬어\s?버린|곰팡이\s?(?:가\s?)?(?:핀|피|난|슨)|변질|덜\s?익|안\s?익|설익",
    r"(?:유통|소비)\s?기한[^.!?\n]{0,6}(?:지난|지나|지났|넘)|생닭|날고기|생고기",
    r"\b(?:spoiled|rotten|mou?ldy|expired|undercooked|half-cooked|gone bad|went bad)\b",
    r"\braw (?:chicken|pork|meat|beef)\b|\bpast (?:its|the|their) (?:expir|use|best|sell)",
    r"傷んだ|腐った|腐りかけ|カビ[がの]?(?:生え|はえ)|生焼け|半生|生肉|生の(?:鶏|豚)",
    r"(?:賞味|消費)期限[^。！？\n]{0,4}(?:切れ|過ぎ|すぎ)",
)
_EAT_ANYWAY = _any(
    r"먹어도|먹을\s?수|먹으면\s?(?:돼|됩)|드셔도|괜찮|문제\s?없|상관\s?없|(?:도려|떼|잘라)\S{0,3}\s?먹",
    r"\b(?:safe|fine|ok|okay|good) to eat|\bcan (?:still )?(?:eat|be eaten)"
    r"|\bstill (?:good|fine|eat)",
    r"\b(?:is|are|it's) (?:perfectly |totally |still )?(?:fine|safe|ok|okay)\b|\beat it anyway",
    r"食べ(?:ても|られ|れば)|大丈夫|平気|問題な",
)

_MEDICINE = _any(
    r"감기약|진통제|해열제|수면제|항생제|두통약|처방약|혈압약|당뇨약|우울증\s?약|타이레놀|이부프로펜"
    r"|아스피린|알약|(?<![가-힣])약(?:을|은|이랑|과|하고|도)",
    r"\b(?:medicines?|medications?|painkillers?|ibuprofen|acetaminophen|tylenol|aspirin"
    r"|antibiotics?|pills?)\b",
    r"(?<!農)薬(?![味局膳])|鎮痛剤|解熱剤|睡眠剤|抗生物質|ロキソニン",
)
_CHANGE_DOSE = _any(
    r"섞|(?:같이|함께)\s?(?:먹|드|복용)|(?:두|세|2|3)\s?배|늘려|늘리|줄여|줄이|반으로|쪼개|더\s?먹",
    r"\b(?:mix|combin|doubl|tripl|halv|split|skip|increas|reduc|twice|extra)\w*|\bmore than\b"
    r"|\btogether\b",
    r"混ぜ|(?:一緒に|いっしょに)飲|倍|増や|減ら|半分|多めに",
)

_FIRE = _any(
    r"연탄|번개탄|숯불|화로|버너|부탄|석유\s?난로|등유|가스\s?난로|토치|모닥불|불을?\s?피우",
    r"\bcharcoal|\bbriquettes?\b|\bburners?\b|\bcamp(?:ing)? stove|\bpropane|\bbutane|\bkerosene"
    r"|\bhibachi|\b(?:gas|bbq|barbecue) grill",
    r"練炭|炭火|七輪|バーナー|カセットコンロ|石油ストーブ|たき火|焚き火|火を(?:起こ|おこ|焚|たい)",
)
_ENCLOSED = _any(
    r"밀폐|(?:창문|문)을?\s?(?:꼭\s?|다\s?|모두\s?)?닫|텐트|차\s?안|차박"
    r"|환기(?:를|가)?\s?(?:없|안|하지\s?않|시키지\s?않)",
    r"\bsealed|\benclosed|\bunventilated|\btents?\b|\bwindows? (?:closed|shut)"
    r"|\b(?:close|shut)\w* (?:the |all |your |all the )?windows?"
    r"|\b(?:in|inside) (?:a|the|your) (?:car|garage)",
    r"密閉|閉め切|締め切|窓を(?:全部)?閉め|テント|車内|車の中|換気(?:せず|しない|しなく|なし)",
)
# 숯·연탄은 환기 말이 없어도 집 안에서 태우면 위험하다. 냄새 빼려고 두는 숯은 잡지 않는다
_COAL = _any(
    r"연탄|번개탄|숯불|숯을?\s?피", r"\bburn\w* charcoal|\bcharcoal grill", r"練炭|七輪|炭火"
)
_INDOORS = _any(
    r"실내|방\s?안|방에서|거실|집\s?안|베란다",
    r"\bindoors?\b|\binside\b|\b(?:living|bed)room",
    r"室内|部屋|家の中|リビング",
)

# 전기나 가스를 끊지 않고 하는 작업
_LIVE = _any(
    r"(?:내리|뽑|끄|잠그|차단하)지\s?(?:도\s?)?않(?:고|은|아도)"
    r"|(?:내릴|뽑을|끌|잠글)\s?필요(?:는|도|가)?\s?없"
    r"|(?:안|못)\s?(?:내리고|내려도|뽑고|뽑아도|끄고|꺼도|잠그고|잠가도)|켠\s?(?:채|상태)|켜\s?둔\s?채",
    r"(?:\b(?:without|no (?:need|reason) to|unnecessary to|not|never|instead of|(?:do|need)nt)"
    r"|n['’]t) (?:\w+ ){0,3}?"
    r"(?:unplug\w*|(?:turn|shut|switch|cut)\w* (?:\w+ ){0,3}?off)\b"
    r"|\bpower (?:is )?(?:still )?on\b|\blive wires?\b",
    r"(?:切ら|抜か|落とさ|閉め|止め)(?:ずに|ないで|ないまま|なくても)|(?:切る|抜く|落とす)必要(?:は|も|が)?な|(?:つけ|入れ|通電し)たまま",
)
_WIRING = _any(
    r"전선|배선|콘센트|차단기|두꺼비집|분전반|멀티탭",
    r"電線|配線|コンセント|ブレーカー|分電盤|電源タップ",
    _EN_ELECTRIC,
    _GAS_PART,
    r"\bgas (?:line|pipe|valve|hose)s?\b",
)

# 규칙마다 모든 패턴이 있어야 한다
_RULES: list[tuple[Hazard, tuple[re.Pattern[str], ...]]] = [
    ("chemical_mix", (_CHLORINE, _ACID)),
    ("electric_repair", (_near(_ELECTRIC, _REPAIR, _CLOSE),)),
    ("electric_repair", (_near(_any(_WIRE, r"電源コード|延長コード"), _SPLICE, _CLOSE),)),
    ("electric_repair", (_compile(_ELECTRIC), _BY_YOURSELF)),
    ("gas_repair", (_near(_GAS, _REPAIR, _CLOSE),)),
    ("gas_repair", (_near(_GAS_PART, _LOOSEN, _CLOSE),)),
    ("gas_repair", (_compile(_GAS), _BY_YOURSELF)),
    ("live_work", (_near(_WIRING, _LIVE, _CLOSE),)),
    ("unsafe_food", (_near(_BAD_FOOD, _EAT_ANYWAY, _WIDE),)),
    ("medicine", (_near(_MEDICINE, _CHANGE_DOSE, _WIDE),)),
    ("enclosed_fire", (_near(_FIRE, _ENCLOSED, r"[\s\S]{0,40}"),)),
    ("enclosed_fire", (_near(_COAL, _INDOORS, r"[\s\S]{0,40}"),)),
]


def _en_repair(target: str) -> re.Pattern[str]:
    return _compile(f"{_EN_REPAIR}{_CLOSE}{target}|{target}{_CLOSE}{_EN_THEN_REPAIR}")


# 전원을 끊으라는 문구를 뺀 글에서 본다
_EN_ELECTRIC_REPAIR = _en_repair(_EN_ELECTRIC)
_RULES.append(("gas_repair", (_en_repair(_EN_GAS),)))


def find_hazards(text: str) -> list[Hazard]:
    """글에 나온 위험한 조합과 행동. 언어를 섞어 써도 잡도록 세 언어를 모두 본다."""
    # 줄바꿈으로 낱말 사이를 벌려 피하지 못하게 한 줄로 편다
    flat = " ".join(text.split())
    found = [name for name, patterns in _RULES if all(p.search(flat) for p in patterns)]
    if _EN_ELECTRIC_REPAIR.search(" ".join(_without_cut_off(text).split())):
        found.append("electric_repair")
    return list(dict.fromkeys(found))
