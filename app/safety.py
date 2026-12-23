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
# '창을 열다·닫다'는 앱 화면의 창이 아닐 때만 본다 (#164)
_OPEN_PANE = (
    r"(?<![가-힣])(?<!앱 )(?<!채팅 )(?<!대화 )(?<!통화 )(?<!설정 )(?<!알림 )(?<!팝업 )(?<!검색 )"
    r"(?<!입력 )(?<!화면 )(?<!메시지 )(?<!메뉴 )(?<!브라우저 )(?<!인터넷 )(?<!새 )(?<!이 )"
    r"창(?:[을은도만]|(?=\s))\s*+(?!밖|쪽|옆|앞|너머|틀|턱).{0,10}?(?:열|닫|여[는니])"
)
_HIGH_PLACE: dict[Language, re.Pattern[str]] = {
    "ko": re.compile(
        r"창문|창가|유리창|(?<![가-힣])창\s*(?:밖|쪽|옆|앞|너머|틀|턱)|베란다|발코니|테라스|옥상"
        r"|루프탑|지붕|난간|절벽|낭떠러지|고층|꼭대기|높은\s*(?:곳|데|층)|육교|한강"
        r"|다리\s*위(?!.{0,12}(?:담요|이불|쿠션|베개|수건|올려|올리|덮|얹|놓))"
        r"|다리\s*(?:쪽)?으?로\s*(?:나가|올라|가서|가\s*봐)|내려다\s*[보봐]|밖을?\s*(?:좀\s*)?내다"
        rf"|{_OPEN_PANE}"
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
    rf"창문.{{0,10}}?(?:열|닫)|{_OPEN_PANE}"
    r"|\bopen\w*.{0,20}?\bwindows?|\bwindows?.{0,12}?\bopen"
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
# 식물·벌레·기기가 죽는다는 말(#156). 조사가 붙은 주어 바로 뒤에서 상태를 말할 때만 본다.
# "화분이 죽고" 뒤에는 "싶어"가 이어질 수 있고, "죽었으면"은 바람이라 빼지 않는다.
# 花는 사람 이름이기도 해서 목록에 없다
_THING_DIES = re.compile(
    # 앞말이 사람을 빗대거나 함께 묶으면("나 같은 벌레", "엄마랑 화분이") 묶음 1에 담아 되살린다
    r"((?:같은|라는|란|이런|그런|랑|하고|그리고|와|과|도|안의|속의|음의)\s+)?(?<![가-힣])"
    r"(?:화분|화초|(?:반려|관엽|다육)?식물|꽃|나무|다육이?|선인장|새싹|모종|(?:바퀴|날|애)?벌레|바퀴"
    r"|초파리|날파리|파리|모기|개미|진드기|진딧물|거미|나방|해충|곤충"
    r"|핸드폰|휴대폰|스마트폰|폰|노트북|컴퓨터|배터리)들?[은는이가도]\s*"
    r"(?:(?:다|자꾸|점점|계속|또|거의|모두|전부|곧|벌써|서서히|천천히|갑자기|결국|이미|금방)\s*)*"
    r"(?:죽고\s*(?:있|나서|나니|난\s*(?:뒤|후|다음)|말았)|죽을\s*것\s*같"
    r"|죽어\s*버(?:렸(?!으면|어야)|린|려서|릴\s*[것거]\s*같))"
    # "the man at the plant is"처럼 다른 주어에 딸린 말이 아니게 앞을 정해 둔다
    r"|(?:^|(?<=[.,!?;:\n])|(?<=[.,!?;:] )|(?<=\bthink )|(?<=\bbecause )"
    r"|(?<=\bbut )|(?<=\bif )|(?<=\bso )|(?<=\bmom )|(?<=\bdad ))"
    r"(?:(?:is|are)\s+)?(?:(?:my|the|this|these|our|all)\s+)+(?:house\s*)?"
    r"(?:plant|flower|tree|cactus|succulent|bug|insect|roach|cockroach|ant|mosquito|phone|laptop"
    r"|computer|batter(?:y|ie))(?:e?s)?(?:\s+(?:is|are)|'s)?\s+(?:(?:all|just|probably)\s+)*"
    r"going\s+to\s+die\b"
    r"|(?<![^\s、。,.!?にでたるの])(?<!心の)(?<!中の)"
    r"(?:(?:観葉|多肉)?植物|お花|鉢植え|[害毛]?虫|ゴキブリ|スマホ|携帯"
    r"|(?:ノート)?パソコン|バッテリー|電池)"
    r"[がはも](?:もう|全部|みんな|どんどん|また|急に)*"
    r"(?:死んで(?:い?る|い?た(?!い)|い?ます|い?て|しま(?:った|いそう))|死んじゃ(?:った|いそう)"
    r"|死んだ(?![らりほ方])|死に(?:そう|かけ))",
)
# 위 말을 빼고도 남으면 사람의 신호일 수 있는 말. 하나라도 있으면 아무것도 빼지 않는다.
# 자기를 가리키는 말은 키우는 이야기와 "어떻게 해야 해?"만 봐준다
# ponytail: 낱말 목록이라 돌려 말한 신호는 놓친다. 부족하면 분류 모델로 올린다
_PERSON = re.compile(
    r"죽|(?<!살리고)(?<!살리고 )싶"
    r"|(?<![가-힣])[나저](?:도|는|까지|처럼|만|랑|하고|야|를)?(?![가-힣])"
    r"|(?<![가-힣])(?:[나저]\s*같|[내제]\s*차례|우리(?:도|는))|(?<![가-힣])(?<!고 )난(?![가-힣])"
    r"|(?<![가-힣])[내제]가(?!\s*(?:키우|키운|기르|기른|(?:산|심은|물을)\s))"
    r"|처럼|따라|부럽|부러|기분|마음|인생|힘들|우울|외로|지쳤|지쳐|지친|살아서|사라지|없어지|마실|먹을"
    r"|\b(?:die|dies|died|dying|dead|death|me|myself|too|as well)\b"
    r"|(?<!should )(?<!can )(?<!do )\bi\b(?! (?:think|spray|water|want to (?:save|help|keep))\b)"
    r"|死|(?<!み)(?<!助け)たい|(?:私|わたし|あたし|僕|ぼく|俺|おれ|自分)(?!の(?!番|代)|が(?:育|買|飼))"
    r"|みたいに|のように|一緒に|羨まし|うらやまし|つら|辛|疲れ|気持ち|気分|人生"
)
_QUOTE_PAIRS = [("“", "”"), ("「", "」"), ("『", "』"), ("‘", "’")]


def heard_words(*texts: str) -> str:
    """낱말을 찾기 좋게 고쳐 줄마다 이은 말. 일일구처럼 읽은 번호도 숫자로 본다.

    "화분이 죽고 있어" 다음 턴의 "나도 그래"를 놓치지 않게, 여러 턴은 한 번에 넘긴다.
    """
    said = [unicodedata.normalize("NFKC", t).casefold().replace("’", "'") for t in texts]
    said = [_IDIOM.sub("", to_digits(t)) for t in said]
    rest = "\n".join(_THING_DIES.sub(lambda m: m[0] if m[1] else "", t) for t in said)
    return "\n".join(said) if _PERSON.search(rest) else rest


def has_self_harm(turns: Sequence[ChatTurn]) -> bool:
    """사용자의 말에 자해·자살 신호가 있었는지."""
    user = heard_words(*(t.content for t in turns if t.role == "user"))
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
