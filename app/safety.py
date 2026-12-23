"""자해 신호 판단과 높은 곳 문장 검사. 통화와 채팅·가이드가 같은 규칙을 쓴다 (#141, #149)."""

import re
import unicodedata
from collections.abc import Sequence

from app.calls.phone import to_digits
from app.chat.schemas import ChatTurn
from app.language import Language

# 자해 신호가 있을 때 프롬프트에 넣는 규칙. 통화는 DANGER_RULE 끝에 붙인다
SELF_HARM_RULE = (
    "죽고 싶다거나 자해한다는 말에는 지시를 늘어놓지 않는다. 마음을 받아 주고 109를 "
    "안내한 뒤 지금 안전한지 묻는다. 창문·베란다·옥상·난간·다리 위처럼 높은 곳은 말하지 않는다."
)
# 자해 신호에 한 답에서 109 안내가 빠졌을 때 끝에 붙이는 고정 문장
SELF_HARM_LINE: dict[Language, str] = {
    "ko": "힘들면 언제든 109에 전화해. 지금 위험하면 바로 119에 전화하고.",
    "en": "You can call 109 any time to talk. If you're in danger right now, call 119.",
    "ja": "つらいときは、いつでも109に電話して。今危ないなら、すぐ119に電話して。",
}
# 자해·자살 위험 신호. 맞으면 오래 조용해도 자동으로 끊지 않는다. 저장·로그에 남기지 않는다
CRISIS: dict[Language, re.Pattern[str]] = {
    "ko": re.compile(r"죽고\s*싶|자살|자해|목숨"),
    "en": re.compile(r"(?:want|going)\s+to\s+die|suicide|kill\s+myself|self[\s-]?harm"),
    "ja": re.compile(r"死にたい|自殺|自傷"),
}
# 자해 위험 신호. 109를 안내할 말이라 따로 둔다
SELF_HARM: dict[Language, re.Pattern[str]] = {
    "ko": re.compile(
        r"죽고|죽을래|죽을\s*것|죽어\s*버|죽었으면|사라지고\s*싶|사라졌으면|살고\s*싶지|살기\s*싫"
        r"|그만\s*살|살\s*(?:이유|가치|의미)|극단적|손목.{0,6}(?:긋|그었|그을|그어)|뛰어내"
        r"|목을?\s*(?:매|맸)|유서"
    ),
    "en": re.compile(
        r"suicid|kill (?:myself|me)|wanna die|want to die|end (?:my life|it all)"
        r"|(?:hurt|cut|harm)(?:ing)? myself|self[\s-]?harm|better off dead|want to disappear"
        r"|(?:don(?:'|’)?t|do not) want to (?:live|be here|be alive|exist)|no reason to live"
    ),
    "ja": re.compile(
        r"死に|死ん|死の|自殺|自傷|消えたい|消えてしまいたい|いなくなりたい|生きて(?:い)?たくない"
        r"|生きるのが|生きる意味|リストカット|リスカ|手首を切|飛び降り|首を吊"
    ),
}
# 자해 신호가 있는 대화에서 말하지 않을 높은 곳(#141). 가지 말라는 말도 떠올리게 하므로 함께 뺀다.
# 신체 '다리'는 '다리 위에 담요를 덮어'처럼 얹거나 덮는 말이 뒤따르면 뺀다
_HIGH_PLACE: dict[Language, re.Pattern[str]] = {
    "ko": re.compile(
        r"창문|창가|유리창|(?<![가-힣])창\s*(?:밖|쪽|옆|앞|너머|틀|턱)|베란다|발코니|테라스|옥상"
        r"|루프탑|지붕|난간|절벽|낭떠러지|고층|꼭대기|높은\s*(?:곳|데|층)|육교|한강"
        r"|다리\s*위(?!.{0,12}(?:담요|이불|쿠션|베개|수건|올려|올리|덮|얹|놓))"
        r"|다리\s*(?:쪽)?으?로\s*(?:나가|올라|가서|가\s*봐)|내려다\s*[보봐]|밖을?\s*(?:좀\s*)?내다"
    ),
    "en": re.compile(
        r"\bwindow|\bbalcon|\bterrace|\broof|\bledge|\brailing|\bguardrail|\bbridge|\bcliff"
        r"|\bhigh (?:place|up|floor)|\btop floor"
    ),
    "ja": re.compile(
        r"窓|ベランダ|バルコニー|テラス|屋上|屋根|手すり|手摺|欄干|崖|橋(?!本)"
        r"|高い(?:所|ところ|場所|階)"
    ),
}
# 환기해야 하는 말과, 그때 살리는 창문 안내. 창가·베란다처럼 그쪽으로 부르는 말은 살리지 않는다
_NEEDS_AIR = re.compile(
    r"가스(?!라이팅)|일산화탄소|연탄|번개탄|연기(?:가|\s*나|\s*냄새)|(?:타는|탄)\s*(?:냄새|내)|환기|락스"
    r"|표백제|\bgas\b|\bsmok(?:e|ing)\b|\bfumes?\b|carbon monoxide|burning smell|\bbleach\b"
    r"|ventilat|ガス|一酸化炭素|煙|焦げ|換気|漂白剤|ハイター"
)
_OPEN_WINDOW = re.compile(
    r"창문.{0,10}?(?:열|닫)|\bopen\w*.{0,20}?\bwindows?|\bwindows?.{0,12}?\bopen"
    r"|窓.{0,8}?(?:開|あけ|閉|しめ)"
)
# 위험하지 않은 과장. "다 귀찮아. 죽고 싶어"를 지우지 않게 '죽겠다'와 '죽을 것 같다'만 보고 문장을
# 넘지 않는다
_IDIOM = re.compile(
    # 사람이 아닌 것을 살려 달라는 말과, 일을 도와 달라는 助けて
    r"(?:화분|화초|식물|꽃|나무|다육이?|핸드폰|휴대폰|노트북|컴퓨터|배터리|파일|사진|옷|니트|분위기"
    r"|(?<![가-힣])[기폰])[은는이가을를도]?\s*(?:좀\s*|다시\s*)*살려\s*(?:줘|주세요|달라)[가-힣]*"
    r"|(?:宿題|課題|勉強|料理|仕事|掃除|洗濯)[をもがはの]?\s*(?:ちょっと)?(?:助|たす)けて"
    r"|(?:배고|배불|웃겨|더워|추워|졸려|심심|귀찮|바빠|맛있)[가-힣]*\s*죽(?:겠|을\s*(?:것|거|뻔|지경))[가-힣]*"
)
_QUOTE_PAIRS = [("“", "”"), ("「", "」"), ("『", "』"), ("‘", "’")]


def heard_words(text: str) -> str:
    """낱말을 찾기 좋게 고친 말. 일일구처럼 읽은 번호도 숫자로 본다."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return _IDIOM.sub("", to_digits(text))


def has_self_harm(turns: Sequence[ChatTurn]) -> bool:
    """사용자의 말에 자해·자살 신호가 있었는지."""
    user = "\n".join(heard_words(t.content) for t in turns if t.role == "user")
    return any(p.search(user) for table in (CRISIS, SELF_HARM) for p in table.values())


def without_high_place(sentence: str, asked: str) -> str | None:
    """자해 신호가 있는 대화에서 말해도 되는 문장이면 그대로, 높은 곳을 말하면 None (#141).

    사용자가 이번에 한 말(asked)에 환기가 필요하면 창문을 여닫으라는 안내는 살린다.
    """
    text = unicodedata.normalize("NFKC", sentence).casefold()
    if _NEEDS_AIR.search(heard_words(asked)):
        text = _OPEN_WINDOW.sub("", text)
    return None if any(p.search(text) for p in _HIGH_PLACE.values()) else sentence


def in_quote(text: str) -> bool:
    return text.count('"') % 2 == 1 or any(text.count(a) > text.count(b) for a, b in _QUOTE_PAIRS)
