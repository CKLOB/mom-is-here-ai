"""모델을 부르기 전에 시키는 말인지 낱말로 거른다 (#225).

대화마다 plan을 거치므로, 시키는 말이 아닌 게 분명하면 모델을 부르지 않는다. 애매하면 모델에
묻는다. 잘못 넘긴 말은 모델이 한 번 더 거른다.

ponytail: 낱말 목록이라 "우유도"처럼 돌려 말한 것은 놓친다. 낱말을 더하는 대신 빠른 판단
모델(app.actions.judge)에 한 번 더 묻는다. is_clear인 말만 묻지 않는다.
"""

import re
import unicodedata
from collections.abc import Iterable
from typing import Literal, NamedTuple

from app.actions.results import mentions

# 시키는 말. 무엇을 시켰는지는 모델이 고르므로 부탁하는 모양이면 넓게 잡는다. 앱의 일이 아닌 부탁
# (_TELL_ME)은 먼저 지운다
_DO_KO = r"추가|등록|저장|기록|메모|예약|삭제|제거|취소|변경|수정|완료|체크|연기|이동|처리|표시"
_VERB_KO = (
    r"넣어|적어|써|잡아|만들어|올려|지워|빼|없애|비워|옮겨|미뤄|늦춰|당겨|바꿔|고쳐|되돌려|돌려"
    r"|내려|담아"
)
_IF_OK = (
    r"(?:넣으|적으|미루|옮기|바꾸|지우|빼|주|추가하|취소하|삭제하|변경하)면\s*(?:안\s*[돼될]|좋)"
)
_ORDER = (
    re.compile(
        r"[가-힣]\s*(?:줘|주[라세실]|줄\s*(?:래|수)|주면\s*(?:안|좋)|줬으면|둬|두[자세]|놔|놓[아을]|버려)"
        rf"|(?:{_DO_KO})\s*(?:좀\s*)?(?:부탁|요?\s*(?:[.!~]|$)|해(?:라|요)?\s*(?:[.!~,]|$)|하자|할래|할게)"
        rf"|(?:{_VERB_KO})(?:라(?![면고])|요?\s*(?:[.!~,]|$))"
        r"|(?:넣|적|미루|옮기|바꾸|지우|빼|고치)(?:자|을래|을게|죠)(?![가-힣])"
        r"|리마인드|알림\s*(?:맞|설정|해)|[거걸]로\s*(?:해|하자)"
        # 목록을 말한 말("할 일로", "장보기에 대파")
        r"|(?:장보기|장\s*볼\s*[것거]|장바구니|살\s*[것거]|할\s*일|목록|리스트|캘린더|일정)(?:에|으?로)"
        r"|(?:빼|지워|취소해|미뤄)도\s*[돼될]"
        rf"|{_IF_OK}"
    ),
    re.compile(
        r"\b(?:add|put|set|schedule|create|book|remind|delete|remove|cancel|clear|erase|move"
        r"|reschedule|postpone|push|delay|change|rename|update|edit|mark|check off|cross off|tick"
        r"|undo|revert|note|write down|jot|drop|scratch|throw|bump|make the|take\b.{1,40}\boff"
        r"|(?:don't|not) (?:let me )?forget)\b"
    ),
    re.compile(
        r"(?:追加|登録|記録|メモ|予約|削除|キャンセル|変更|修正|完了|チェック|延期|移動)\s*(?:お願い|で?(?:[。!]|$))|頼む"
        r"|て(?:[。!、,\s]|$|ね|よ|くれ|ください|もら|ほし|お[いき])|リマインド"
        r"|(?:入れ|書い|消し)と|(?:リスト|買い物|予定|やること)(?:に|から)"
    ),
)
# 동사를 줄인 말("목요일로", "치과 3시"). "지금 카페에"일 수도 있어 분명하지 않다
_SHORT = re.compile(r"[가-힣](?:으?로|에|좀)\s*(?:[.!~]|$)|\d\s*시(?:\s*반)?\s*(?:[.!~]|$)")
# 잊지 않게 알려 달라는 말
_REMIND = re.compile(
    r"(?:라고|도록|하게|않게|때)\s*(?:[가-힣\d:]+\s+){0,3}(?:꼭\s*)?(?:알려|말해|얘기해|깨워)"
    r"|(?:って|ように)(?:教えて|言って)"
)
# 다 했다고 알리는 말. "가스비 냈어"와 "친구랑 싸웠어"는 낱말로 가를 수 없어, 기분이나 몸 이야기
# (_FEELING)가 아니면 지난 일을 말한 문장은 모두 모델에 묻는다
_PAST_KO = "".join(chr(c) for c in range(0xAC00, 0xD7A4) if (c - 0xAC00) % 28 == 20)
_FINISHED = re.compile(
    rf"(?![있겠])[{_PAST_KO}](?:어|음|다|고|지롱|습니다|거든|으니)|(?:끝|끝냄|끝났대|[가-힣]함|(?:^|\s)삼)\s*(?:[.!~]|$)"
    r"|\b(?:bought|picked up|finished|done|completed|got (?:the|some|my)|already|did the|paid|took"
    r"|washed|cleaned|watered|fed|sent|called|returned)\b"
    r"|(?:[っいしけえげべせめれきぎ]た|んだ|済み)(?!ら|っけ|の|か|い)"
)
_FEELING = re.compile(
    r"힘들|싸[웠우]|울었|서운|속상|우울|외로|피곤|지[쳤쳐친]|아[팠프파]|아픈|늦었|혼났|망했|긴장|짜증|행복"
    r"|좋았|재밌|재미|기뻤|뿌듯|설[렜레]|웃[겼겨]|무서|놀랐|졸[렸려]|배고|칭찬|붙었|떨어졌어|못\s*[했잤]|덥|추[웠워]"
    r"|\b(?:sad|tired|lonely|happy|sick|angry|stressed)\b|疲れ|寂し|悲し|楽しかった|嬉し|眠"
)
# 물음으로 끝나도 앞에서 시킨 말: "장보기에 우유 넣고 내일 일정 뭐야?"
_AND = re.compile(
    r"(?:장보기|살\s*것|할\s*일|일정|캘린더|목록|리스트).{0,20}(?:추가하|넣|적|지우|빼)고"
)
_AND_DID = re.compile(r"[샀했냈]고")
_POLITE = re.compile(
    rf"줘|줄\s*(?:래|수)|주[실세]|{_IF_OK}|놓을래"
    r"|\b(?:can|could|will|would) (?:you|we)\b|\bplease\b"
    r"|て(?:くれ|もら|ほし|\?|ね\?)|ください"
)
# 앱의 일이 아닌 부탁
_TELL_ME = re.compile(
    r"(?:알려|가르쳐|설명해|말해|추천해|보여|골라|들려|(?<![가-힣])들어|읽어|찾아|도와"
    r"|위로해|응원해|칭찬해|놀아|봐)\s*"
    r"(?:줘|주\S*|줄\S*)(?:\s*(?:있|안)\S*)?"
    r"|(?:教え|見せ|聞い|手伝っ|助け|話し)て(?:くれ\S*|ください|ほしい|よ|ね)?"
)
# 다른 사람이 한 말을 옮긴 말. 통화 전사는 "그랬어"를 "그래써"로도 적는다. 한 사람의 말이 다음
# 사람, "넣어줘" 같은 부탁, 80자를 넘지 않는다고 보아 긴 말에서도 느려지지 않는다
_WHO_KO = (
    r"(?<![가-힣])(?:엄마|아빠|친구|동생|언니|오빠|형(?=[이은님\s])|누나|남편|아내|와이프|상사|팀장|사장"
    r"|부장|과장|선배|후배|선생|교수|집주인|룸메|할머니|할아버지|어머니|아버지|이모|고모|삼촌)"
)
_SAID_KO = (
    r"(?:했|해[써쓰서]|해(?=\s*(?:[.!~,?]|$))|하[셨셔시신더던는네길]|그[랬래러르]|말[했하씀]|말해[써서]"
    r"|부탁[했하])[가-힣]*"
)
# "사 오라고 했어", "사 오라 그래써", "사 오랬어", "사 오라던데"
_TOLD_KO = (
    rf"[줘요해라자다냐]['\"”」]?\s*(?:이?라)?[고구]\s*{_SAID_KO}"
    rf"|라\s*{_SAID_KO}|(?<![그달])랬[가-힣]+|(?<![그빨])래[써쓰]|라(?:던데|더라|더니)[가-힣]*"
)
_REPORTED_KO = re.compile(
    rf"{_WHO_KO}(?!랑|하고|한테|에게)[가-힣]*\s(?:(?!{_WHO_KO}|줘\s).){{0,80}}?"
    rf"(?:{_TOLD_KO}|(?<!혼)[자냐다]\s*그[랬래러르][가-힣]*|[자냐다](?:던데|더라)[가-힣]*"
    r"|(?:(?<![빨노아미원그모])래|(?<![침상기군세시반무])대|[재쟤냬냐])"
    r"(?:요|서|[써쓰]|는데)?(?![가-힣])|[랬댔][가-힣]+)"
)
# "言われた", "言ってる"의 활용. 통화 전사는 쉼표가 빠질 수 있어 "から" 앞이나 한자, 가타카나 앞에서
# 멈춘다. 뒤는 내가 시킨 말일 수 있다. "けど牛乳も買ってきてって"는 이어서 옮긴 말이다
_TAIL_JA = (
    r"[ぁ-ん]*?(?=から|ので|けど|[^ぁ-ん]|$)(?:(?!から|ので)\w{0,80}?[てでこ]い?って(?=\W|$))?"
)
# 누가 한 말인지 없으면 문장 앞부터 옮긴 말로 본다. "넣으라고 했잖아"는 앱에 다시 시킨 말이다
_TOLD = re.compile(
    rf"(?!.{{0,6}}했[잖지])(?:{_TOLD_KO})|[てでこ]い?(?:って|と)(?:言(?!って)|頼){_TAIL_JA}"
)
_I_SAID = re.compile(r"(?<![가-힣])(?:내가|나는|난|제가)\s")
_EN_DO = r"(?:add|put|set|schedule|book|remind|delete|remove|cancel|move|change|mark|check|note)"
_REPORTED_EN = re.compile(
    r"\b(?:(?:my|the|our|his|her)\s+)?(?!(?:i|we|you)\b)[\w']+\s+"
    r"(?:(?:told|asked)\s+(?:me|us)|wants?\s+(?:me|us)\s+to|said|says)\b[\s,:\"']*(?:to\s+)?[\w']*"
    r".*?(?=[,;.!?]|\b(?:so|but|please|can you|could you|then)\b"
    rf"|(?<!\bto\s)(?<!\band\s)\b{_EN_DO}\b|$)"
)
_WHO_JA = (
    r"(?:母|父|姉|兄|妹|弟|友達|友だち|彼女?|夫|妻|旦那|上司|先生|ママ|パパ|ルームメイト|同僚|ばあちゃん"
    r"|じいちゃん)(?:さん|ちゃん)?[がはもに]"
)
_REPORTED_JA = re.compile(
    rf"{_WHO_JA}(?:(?!{_WHO_JA}).){{0,80}}?"
    r"(?:(?:[てでろなうるただよねくすむつぶぬぐ]|[こさなた]い)"
    rf"(?:(?:って|と)(?:言(?!って(?:$|\W|ね|よ|くだ))|頼){_TAIL_JA}|って(?!言))|[ただるい](?:らしい|そうだ|そうです))"
)
_EN_QUESTION = re.compile(
    r"^(?:how|what|when|where|why|who|which|did|do|does|is|are|was|were|should|can i|may i|if)\b"
)


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("’", "'").strip()


def _own(sentence: str) -> str:
    """다른 사람의 말을 옮긴 부분을 뺀 문장. "엄마가 우유 사 오래 넣어줘"에서 뒤만 남는다."""
    for pattern in (_REPORTED_KO, _REPORTED_EN, _REPORTED_JA):
        sentence = pattern.sub(" ", sentence)
    if not _I_SAID.search(sentence) and (told := list(_TOLD.finditer(sentence))):
        # "우유 넣어줘 사 오라고 했어"의 앞은 내가 시킨 말이다
        before = sentence[: told[-1].start()].rfind("줘 ") + 1
        return f"{sentence[:before]} {sentence[told[-1].end() :]}"
    return sentence


def _is_order(sentence: str, *, clearly: bool = False) -> bool:
    if _REMIND.search(sentence) and (not clearly or _POLITE.search(sentence)):
        return True
    text = _TELL_ME.sub(" ", _own(sentence))
    if not clearly and (_AND.search(text) or _AND_DID.search(text)):
        return True
    asks = text.rstrip().endswith("?") or _EN_QUESTION.search(text) is not None
    if asks and not _POLITE.search(text):
        return False
    if any(p.search(text) for p in _ORDER):
        return True
    if clearly:
        return False
    if _SHORT.search(text):
        return True
    return _FINISHED.search(text) is not None and not _FEELING.search(text)


# 목록 이름을 말했으면 바꾸라는 말로 본다: "취소됐다 달력에서 없애야지"
_LIST = re.compile(
    r"장바구니|달력|캘린더|목록|리스트|할\s*일|살\s*[것거]|\b(?:list|calendar|to-?dos?|tasks)\b"
    r"|リスト|カレンダー|やること"
    # "사야겠다 적어 둘래"
    r"|(?:적어|써|기록해)\s*(?:두|둘|둬|놓|놔|놀)"
)
_CANCELED = re.compile(
    r"취소\s*(?:됐|되었|됬|된대|돼\s*버)|없어졌|\b(?:is|was|got|been) (?:cancell?ed|called off)\b"
    r"|(?:キャンセル|中止)に?な|なくなった"
)
_DUTY = re.compile(
    r"[가-힣]야\s*(?:돼|되|됨|해|하는|할|겠|지)"
    r"|\b(?:have|has|got|ought) to\b|\b(?:gotta|needs?|should)\b"
    r"|(?:なきゃ|なくちゃ|なければ|ないと)"
)
# 일정이 바뀌었다는 소식이나 이미 바꿨다는 말
_CHANGED = re.compile(
    r"바뀌었|바뀌어|바뀐|바뀜|바꼈|(?:변경|연기)\s*(?:됐|되었|된)|(?:미뤄|당겨|옮겨|늦춰)\s*[졌진]|밀렸"
    r"|바꿨|옮겼|미뤘|늦췄|당겼"
    r"|\b(?:got|was|is|are|were|been|has|have|had|i|we|he|she|they)\s"
    r"(?:moved|changed|pushed|postponed|rescheduled|delayed|bumped)\b"
    r"|(?:変わ|早ま|(?:変更|延期|[時半分曜日])\s?にな)(?:った|っちゃ|りました)"
    r"|(?:ずれ|延び)(?:た|ちゃ|ました)"
)
# 아직 하지 않았다고만 한 말: "무는 샀고 배추는 아직"
_LEFT = re.compile(
    r"아직|(?:못|안)\s?[샀했]|\bnot\b.{0,30}\byet\b|\b(?:haven't|hasn't|didn't)\b|まだ"
)


def asks(message: str) -> bool:
    """바꾸라거나 적어 두겠다는 말, 목록 이름이 있는지. 다 했다는 말만으로는 아니다."""
    text = _TELL_ME.sub(" ", _plain(message))
    cues = (*_ORDER, _SHORT, _REMIND, _AND, _POLITE, _LIST)
    return any(p.search(text) for p in cues)


def only_canceled(message: str) -> bool:
    """약속이 취소됐다는 소식만 있고 지우라는 말은 없는지."""
    return _CANCELED.search(_plain(message)) is not None and not asks(message)


def only_changed(message: str) -> bool:
    """일정이 바뀌었다는 소식만 있고 고치라는 말은 없는지."""
    return _CHANGED.search(_plain(message)) is not None and not asks(message)


def only_duty(message: str) -> bool:
    """해야 한다거나 아직 하지 않았다는 말만 있고 적어 두라는 말은 없는지."""
    text = _plain(message)
    return (_DUTY.search(text) or _LEFT.search(text)) is not None and not asks(message)


# 매주, 매일처럼 되풀이한다는 말
_ALWAYS = re.compile(
    r"마다|매[일주달월년]|늘\s|항상|\b(?:every|always|usually|often)\b|毎|ごと|いつも"
)
_I_AM = re.compile(r"(?<![가-힣])(?:나|난|나는|내가|저|전|저는|제가|우리|우린)\s|私|僕|俺")
_NIEUN = "".join(chr(c) for c in range(0xAC00, 0xD7A4) if (c - 0xAC00) % 28 == 4)
# 지금 하거나 할 일을 알리며 끝나는 말. 한 글자 낱말은 이름의 끝("요가")일 수 있어 통째로 본다
_TELLS_KO = re.compile(
    r"(?:가|와|봐|사|타|자|써|싸|해|(?:나|들어|올라|내려|돌아|걸어|놀러|다녀|데리러)가"
    r"|(?:나|사|다녀|놀러)와|만나|일어나|떠나|끝나|모여|보여|다녀"
    r"|[가-힣]+(?:해|어|아|려|셔|워|져|쳐|켜|겨|봐|써|돼|데|거든|더라)"
    rf"|[가-힣]*(?:(?:니|있|[{_NIEUN}])다|[하가있]네))요?"
)
# 동사로 끝난 것처럼 보이는 이름
_NOUN_KO = re.compile(
    r"(?:영|국|한국|일본|중국|외국|독일|고등|연|문|장)어|샤워|육아|올해|새해|가운데"
)
_IS_KO = re.compile(r"[가-힣\d]+(?:이야|거야|이에요|예요)")
_PAST_END = re.compile(rf"(?!있)[{_PAST_KO}](?:어|다|거든|는데|습니다)요?$")
# "나 매일 청소기 돌려". 앞에 "나"가 없으면 시킨 말일 수 있다
_I_DO = re.compile(r"(?:써|만들어|돌려|비워|담아|고쳐)요?")
_TELLS_EN = re.compile(
    r"(?:(?:oh|so|well|and|but|hey|yeah),?\s)*(?:i|we)(?:'m|'re|'ll)?\s(?!(?:need|want|would)\b)\w"
)
_I_EN = re.compile(r"\b(?:i|we)\s(?!(?:need|want|would)\b)\w")
_TELLS_JA = re.compile(r"(?:[うくぐすつぬぶむる]|ます)(?:ん(?:だ|です))?(?:よ|ね|の|けど)*$")
_IS_JA = re.compile(r"(?:だ|です)(?:よ|ね|けど)*$")


def _tells(sentence: str) -> bool:
    """습관이나 할 일을 말하기만 한 문장인지."""
    text = " ".join(sentence.strip(" .!~。").split())
    habit, mine = _ALWAYS.search(text) is not None, _I_AM.search(text) is not None
    last = text.rpartition(" ")[2]
    if habit and mine and _I_DO.fullmatch(last):
        return not asks(text.removesuffix(last))
    if not text or asks(sentence) or _POLITE.search(sentence) or re.search(r"お願い|頼", text):
        return False
    if _TELLS_EN.match(text) or habit and _I_EN.search(text) or _TELLS_JA.search(text):
        return True
    if _IS_JA.search(text) or _IS_KO.fullmatch(last):
        # "엄마 생신 1월 5일이야"는 적어 달라는 말일 수 있다
        return habit or mine
    if _NOUN_KO.fullmatch(last) or not _TELLS_KO.fullmatch(last):
        return False
    return habit or not _PAST_END.search(last)


def _says_done(sentence: str) -> bool:
    """다 했다는 말이 있는지. "行くんだ"는 "飲んだ"와 달리 지난 일이 아니다."""
    return bool(_FINISHED.search(sentence) and not _TELLS_JA.search(sentence.strip(" .!~。")))


def only_tells(
    message: str,
    title: str = "",
    others: Iterable[str] = (),
    *,
    habit: bool = False,
    done: bool = False,
) -> bool:
    """습관이나 약속을 말하기만 하고 시키지는 않았는지 (#267). title이 있으면 그 이름을 말한 문장만
    보고, others는 함께 낸 다른 일의 이름이다. habit이면 되풀이한다는 말도 있어야 한다. done이면
    다 했다는 말도 없는지 본다 (#270).

    "내일 3시 치과"처럼 이름으로 끝난 말과 "예약 잡혔어"처럼 지난 일은 시킨 말일 수 있어 아니다.
    """
    sentences = [s for s in _sentences(message) if s.strip(" .!~。")]
    told = [s for s in sentences if title and mentions(title, s)] or sentences
    if not told or not all(map(_tells, told)) or habit and not any(map(_ALWAYS.search, told)):
        return False
    if done and any(map(_says_done, told)):
        return False
    # "나 화요일마다 친구 만나. 할 일에 넣어줘"는 시킨 말이다. 넣으라는 것이 다른 일이면 아니다
    orders = [
        s
        for s in sentences
        if s not in told
        and (asks(s) or _POLITE.search(s) or done and _says_done(s) and not _FEELING.search(s))
    ]
    return all(any(mentions(o, s) for o in others) for s in orders)


def _sentences(message: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?。\n])", _plain(message)) if s]


def only_reported(message: str, *, done: bool = False) -> bool:
    """다른 사람의 말만 옮기고 스스로 시킨 말은 없는지. done이면 내가 했다는 말도 없는지 본다."""
    sentences = _sentences(message)
    own = [_own(s) for s in sentences]
    if own == sentences:
        return False
    return not any(asks(s) or done and _FINISHED.search(s) for s in own)


# 남에게 보이는 일을 시키는 영어. "I should post"나 "how do I share"는 아니다
_SHARE_EN = re.compile(
    r"(?:^|[,.!]\s*|\b(?:please|and|then|(?:can|could|will|would) you(?: please)?)\s)"
    r"(?:post|share|publish|upload|save|unsave|send|make|pay)\b"
)
_PARENT_KO = r"(?:엄마|아빠|어머니|아버지|어머님|아버님|부모님|엄빠)"
# "물어봐 줘"는 남을 거쳐 알아봐 달라는 말이라 _TELL_ME가 지운다. 부모님을 말했을 때만 되살린다
_ASK_FOR_ME = r"\S{0,4}\s?(?:봐\s?)?(?:줘(?![야도서])|주[라세실]|줄\s?(?:래|수))"
_TO_PARENT = (
    re.compile(
        rf"{_PARENT_KO}(?:님)?(?:한테|에게|께|보고)\s?.{{0,300}}?"
        rf"(?:물어|여쭤|여쭈|전해|전달|말해|알려|보내|질문|답){_ASK_FOR_ME}"
        rf"|{_PARENT_KO}(?:님)?(?:이|가|께서|의|\s(?:질문|편지|메시지|말))\s?.{{0,300}}?답{_ASK_FOR_ME}"
    ),
    re.compile(
        r"(?:^|[,.!]\s*|\b(?:please|and|then|(?:can|could|will|would) you(?: please)?)\s)"
        r"(?:ask|tell|text|message|send|reply to|answer|let)\b.{0,60}?"
        r"\b(?:mom|mum|mother|dad|father|parents)\b"
    ),
    re.compile(
        r"(?:母|ママ|父|パパ|両親|親)(?:さん)?(?:に|の質問に).{0,300}?"
        r"(?:聞い|伝え|送っ|言っ|教え|返事し|返信し|答え)て(?:[。!！]|$|ください|くれ|ほし|もら|おい)"
    ),
)
# AI에게 한 말: "엄마, 내 질문에 답해 줘"
_TO_ME = re.compile(
    r"(?:내|제)\s?(?:질문|말|물음)|나한테|저한테|\bmy question\b|\b(?:tell|send) me\b"
)
# "올려 줘서 고마워", "넣어 줬어?"는 시킨 말이 아니다
_ALREADY = re.compile(r"[가-힣]{1,6}\s?(?:줘[서야도]|줬)\S*")


def own_sentences(message: str) -> list[str]:
    """옮긴 말과 이미 해 준 일을 뺀 문장들."""
    return [_own(_ALREADY.sub(" ", s)) for s in _sentences(message)]


def asks_now(message: str) -> bool:
    """이미 해 줘서 고맙다거나 해 줬는지 묻는 말을 빼고도 시킨 말이 있는지."""
    return asks(_ALREADY.sub(" ", _plain(message)))


def to_parent(message: str) -> bool:
    """부모님께 묻거나 답하거나 전해 달라고 시킨 말인지. 옮긴 말과 AI에게 한 말은 아니다."""
    return any(
        any(p.search(own) for p in _TO_PARENT) and not _TO_ME.search(own)
        for own in map(_own, _sentences(message))
    )


def asks_to_share(message: str) -> bool:
    """다른 사람에게 보일 것을 올리거나 고치거나 지우라고 분명히 시킨 말인지."""
    for own in own_sentences(message):
        asking = own.rstrip().endswith("?") or _EN_QUESTION.search(own)
        if _is_order(own, clearly=True) or (
            _SHARE_EN.search(own) and (not asking or _POLITE.search(own))
        ):
            return True
    return False


_MARK = re.compile(r"완료|체크|표시|처리|\b(?:mark|check|tick|cross)\b|完了|チェック|済み")


def asks_to_mark(message: str) -> bool:
    """했다고 알리기만 한 것이 아니라 완료로 표시해 달라고 했는지."""
    return is_clear_order(message) and _MARK.search(_plain(message)) is not None


def may_be_order(message: str) -> bool:
    """시키거나 다 했다고 알리는 말이 있을 수 있는지. 문장마다 본다."""
    return any(_is_order(s) for s in _sentences(message))


def is_clear_order(message: str) -> bool:
    """앱에 분명히 시킨 말("넣어줘", "취소해", "add")인지. 다 했다는 말과 동사를 줄인 말은 아니다.

    하지 못했다고 알릴지만 정하고, 실행에는 쓰지 않는다. 채팅은 server의 isClearOrder가 같은 일을
    한다.
    """
    return any(_is_order(s, clearly=True) for s in _sentences(message))


# 무엇을 바꾸라는 말인지 알 수 있는 목록 이름
_LISTS = {
    "SHOPPING": re.compile(
        r"장보기|장\s*볼\s*[것거]|장바구니|살\s*[것거]|쇼핑\s*(?:목록|리스트)"
        r"|\bshopping list\b|買い物"
    ),
    "TASK": re.compile(r"할\s*일|투두|\bto-?do(?:s| list)?\b|やること"),
    "EVENT": re.compile(r"일정|캘린더|달력|\bcalendar\b|\bevent\b|予定|カレンダー"),
    "PANTRY": re.compile(r"집에\s*있는\s*[것거]|\bpantry\b|家にある"),
}
_ADDS = re.compile(r"넣|적어|추가|등록|올려|담아|기록|\b(?:add|put)\b|入れ|追加|登録")
_TAKES_OUT = re.compile(
    r"지워|지우|빼|삭제|없애|취소|\b(?:delete|remove|cancel)\b|消し|削除|キャンセル"
)


def adds(message: str) -> bool:
    """무엇을 더하라고 분명히 시킨 말인지."""
    text = _plain(message)
    return bool(is_clear_order(message) and _ADDS.search(text) and not _TAKES_OUT.search(text))


def names_list(message: str) -> bool:
    """일정, 할 일, 장보기, 집에 있는 것의 목록 이름을 말했는지."""
    text = _plain(message)
    return any(words.search(text) for words in _LISTS.values())


def list_order(message: str) -> str | None:
    """목록 이름을 말하며 넣거나 지우라고 분명히 시킨 말의 종류("ADD_SHOPPING"). 갈리면 None이다."""
    found = {
        f"{verb}_{name}"
        for s in _sentences(message)
        if _is_order(s, clearly=True)
        for name, words in _LISTS.items()
        for verb, verbs in (("ADD", _ADDS), ("DELETE", _TAKES_OUT))
        if words.search(_own(s)) and verbs.search(_own(s))
    }
    return found.pop() if len(found) == 1 else None


def tells_news(message: str) -> bool:
    """기분이나 지난 일을 말하는지."""
    text = _plain(message)
    return (_FEELING.search(text) or _FINISHED.search(text)) is not None


_YES = (
    r"응+|웅|어+|네+|넵|예|그래|좋아|맞아|ㅇㅇ|ㅇㅋ|오케이|ok(?:ay)?|당연하지|물론"
    r"|(?:그렇게\s*|그냥\s*)?(?:해|진행해|부탁해)(?:\s*(?:줘|주세요|요|도\s*돼))?"
    r"|yes|yeah|yep|yup|sure|please(?: do)?|go ahead|do it"
    r"|はい|うん|ええ|お願い(?:します)?|いいよ|そうして"
)
_IT = r"(?:(?:그거|그것|이거|이것)(?:를|을)?\s*)?(?:좀\s*)?"
_KO_DO_IT = r"(?:\s*(?:줘|주세요|줄래|버려|요|도\s*돼))?"
_JA_DO_IT = r"(?:ください|ね|いいよ)?"
# 확인을 묻는 글의 낱말과, 대상 없이 그 일을 다시 시키는 말. "다 지워줘"는 다른 것까지 뜻할 수
# 있어 뺀다
_SAME_WORK = tuple(
    (
        re.compile(asked),
        rf"{_IT}(?:{ko}){_KO_DO_IT}|(?:{en}) (?:it|that|them)|(?:それ[をも]?)?(?:{ja}){_JA_DO_IT}",
    )
    for asked, ko, en, ja in (
        (
            r"지[우울워]|삭제|delete|remove|消|削除",
            r"지워|삭제해|빼|없애",
            r"delete|remove",
            r"(?:消|削除)して",
        ),
        (
            r"바[꾸꿀]|고칠|update|変更",
            r"바꿔|옮겨|변경해|수정해|고쳐",
            r"change|move|update",
            r"変更して|変えて",
        ),
        (r"미[루룰]|postpone|延期", r"미뤄|연기해", r"postpone|move", r"延期して"),
        (
            r"표시|complete|check|完了|チェック",
            r"표시해|체크해|완료해",
            r"mark|check",
            r"完了にして|チェックして",
        ),
        (r"올릴", r"올려|등록해|공유해", r"post|share|publish", r"載せて|投稿して|共有して"),
        (
            r"보낼|전할|물어볼",
            r"보내|전해|전달해|물어봐",
            r"send|ask",
            r"送って|伝えて|聞いて",
        ),
        # 폰이 하는 일 (#238)
        (r"전화를 걸", r"(?:전화\s*)?(?:걸어|해)", r"call|dial", r"電話して|かけて"),
        (r"담을까", r"담아", r"add", r"入れて"),
    )
)
_NO = (
    r"아니(?:야|요|에요)?|아냐|아뇨|노|됐어|(?:하|지우)지\s*마(?:세요|요)?|그만(?:둬|해)?|안\s*할래"
    r"|(?:그냥\s*|그대로\s*)?(?:놔\s*|내버려\s*)?(?:둬|두자|둘래|두세요)|취소(?:해)?(?:\s*(?:줘|주세요|요))?"
    r"|no|nope|nah|cancel(?: it| that)?|don't|stop|never ?mind|keep it|leave it"
    r"|いいえ|いや|ううん|やっぱり|やめて|キャンセル(?:して)?|しないで|消さないで"
)


def _only(words: str) -> re.Pattern[str]:
    # _plain이 "ㅇㅇ"의 글자를 바꾸므로 낱말도 같이 바꾼다
    words = unicodedata.normalize("NFKC", words)
    # 한 낱말을 두 가지로 읽을 수 있으면("ㅇㅇ") 되짚는 수가 낱말마다 두 배가 된다. (?>)로 막는다
    return re.compile(rf"(?>(?:{words})(?:[\s,、.。!~]+|$))+")


_ONLY_YES, _ONLY_NO = _only(_YES), _only(_NO)
# 묻는 글에 있는 이름. "지우개 사기"의 "지우"를 지우는 일로 보지 않는다
_NAMED = re.compile(r"'[^']*'|「[^」]*」|: .*")
# 확인으로 보면 안 되는 말. 모델이 CONFIRM이라고 해도 쓰지 않는다
_HESITATES = re.compile(
    r"글쎄|잠깐|잠시|말까|말고|지\s*[마말]|아니|모르|뭐|\bnot?\b|don't|\bwait\b|what"
    r"|待って|ちょっと|いや|ない"
)


def says_yes(message: str, pending: str) -> bool:
    """물어본 일을 하라는 말뿐인지. 대상을 말하지 않고 같은 일을 다시 시킨 말("빼 줘")도 그렇다."""
    asked = _NAMED.sub(" ", _plain(pending))
    again = [words for work, words in _SAME_WORK if work.search(asked)]
    return _only("|".join([_YES, *again])).fullmatch(_plain(message)) is not None


# 말을 고르며 내는 소리. "응"과 헷갈릴 수 있어 거절에서만 뗀다
_WELL = re.compile(r"^(?>(?:음+|흠+|아+|어+|에이|u+m+|h+m+|うーん|えっと)[\s,、.~]+)+")


def says_no(message: str) -> bool:
    return _ONLY_NO.fullmatch(_WELL.sub("", _plain(message), count=1)) is not None


# "어"는 말을 꺼내는 소리일 수 있어 넣지 않는다. "네 생각엔"의 "네"는 대답이 아니다
_YES_THEN = re.compile(
    unicodedata.normalize(
        "NFKC",
        r"(?:응+|웅|네+(?=\s?[,、.。!~]|\s(?:그리고|또)\s)|넵|예|그래|좋아"
        r"|ㅇㅇ|ㅇㅋ|오케이|ok(?:ay)?|yes|yeah|yep|yup|sure|はい|うん)"
        r"(?:\s?[,、.。!~]+\s?|\s)"
        r"(?P<also>(?:그리고|또|and|also|それと|それから|あと)(?![가-힣a-z]))?",
    )
)
_LIMITS = re.compile(
    r"근데|그런데|그래도|하지만|대신|빼고|만\s|\b(?:but|only|except|instead|keep)\b|でも|けど|だけ"
)


def yes_then(message: str) -> Literal["", "yes", "also"]:
    """확인을 기다릴 때 "응"으로 시작해 다른 말을 이었는지. "응 그리고"처럼 이으면 "also"다.

    뒤집거나("응 근데 하지 마") 일부만 고른 말("응 두부만")은 아니다.
    """
    text = _plain(message)
    m = _YES_THEN.match(text)
    if m is None or _HESITATES.search(text) or _LIMITS.search(text):
        return ""
    return "also" if m["also"] else "yes"


def hesitates(message: str) -> bool:
    return _HESITATES.search(_plain(message)) is not None


# 1100-11ff는 정규화한 "ㅋㅋ", "ㅠㅠ"의 글자다
_SMALL_TALK = _only(
    rf"{_YES}|{_NO}|안녕(?:하세요|히\s*\w+)?|하이|반가워(?:요)?|고마워(?:요)?|고맙\w*|감사\w*|미안(?:해)?(?:요)?"
    r"|잘\s*자(?:요)?|굿(?:모닝|나잇)|좋은\s*(?:아침|밤)(?:이야)?|수고\w*|사랑해(?:요)?|엄마|아빠|[\u1100-\u11ff]+|[하호헤히]+"
    r"|hi|hello|hey"
    r"|(?:good )?(?:morning|night|evening)|thanks|thank you|thx|bye|see you|lol|haha\w*"
    r"|mom|dad|おはよう(?:ございます)?|こんにちは|こんばんは|おやすみ(?:なさい)?|ありがとう(?:ございます)?|ごめん(?:ね)?"
    r"|バイバイ|お母さん|お父さん"
)


def is_small_talk(message: str) -> bool:
    """인사나 "응", "됐어"뿐인지."""
    return _SMALL_TALK.fullmatch(_plain(message)) is not None


_ASKS_WHAT = re.compile(
    r"뭐|뭘|뭔|무슨|무엇|왜|어떻게|어떡|언제|어디|누구|누가|얼마|몇|어느|\b(?:how|what|why|where|when|who|which)\b"
    r"|何|なに|なぜ|なんで|どう|いつ|どこ|誰|いくら"
)


def is_clear(message: str) -> bool:
    """규칙이 명령이 아니라고 한 말이 더 물을 것도 없는지. 인사, 한두 글자, "뭐·왜" 같은 물음만이다.

    "내일로 옮길 수 있어?"는 물음 모양이어도 시키는 말일 수 있어 분명하지 않다.
    """

    def clear(sentence: str) -> bool:
        if len(re.findall(r"\w", sentence)) <= 2 or _SMALL_TALK.fullmatch(sentence):
            return True
        return sentence.endswith("?") and _ASKS_WHAT.search(sentence) is not None

    return all(clear(s.strip()) for s in re.split(r"(?<=[.!?。\n])", _plain(message)))


_JUST = r"방금|아까|금방|전에?"
_UNDO = re.compile(
    rf"(?:(?:아니|아|어|좀|조금|{_JUST}|네가|내가|한|했던|바꾼|넣은|추가한|지운|고친|그|거|것|걸|일|을|를|은|는"
    r"|다시|도로)\s*)*"
    r"(?:취소|(?P<back>되돌려|되돌리|원래대로))\s*(?:해|하|돌려)?\s*(?:놔|놓아)?\s*(?:줘|주세요|줄래|자|요)?[\s.!~?]*"
    r"|(?:please\s+)?(?P<en>undo|revert)"
    r"(?:\s+(?:that|it|the last (?:one|change|thing)|what you just did))?"
    r"(?:,?\s+please)?[\s.!]*"
    r"|(?:(?:さっき|今|いま|前|それ|の|を|は)\s*)*(?:取り消し|キャンセルし|(?P<ja>元に戻し|戻し))て"
    r"(?:ください|くれる)?[\s。!?]*"
)


def undo_words(message: str) -> str | None:
    """되돌리라는 말뿐이면 "back"(되돌려줘), "just"(방금 거 취소해줘), "bare"(취소해줘), "it"(그거
    취소해줘) 가운데 하나. 다른 말이 섞였으면 None."""
    text = _plain(message)
    m = _UNDO.fullmatch(text)
    if m is None:
        return None
    if m["back"] or m["en"] or m["ja"]:
        return "back"
    if re.search(rf"{_JUST}|さっき|今|いま", text):
        return "just"
    return "it" if re.search(r"그|거|것|걸|일|それ", text) else "bare"


class Change(NamedTuple):
    title: str
    new: str


_EN_TIME = (
    r"(?:\d{1,2}(?::\d{2})?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s?[ap]\.?m\.?)?"
)
_EN_CHANGE = (
    re.compile(
        r"(?:(?:please|can you|could you) )?(?:change|move|push|shift|switch|reschedule) "
        rf"(?:(?:my|the|our) )?(?P<title>[^,.!?]{{1,60}}?) from {_EN_TIME} to (?P<new>{_EN_TIME})"
        r"(?: please)?[ .!?]*"
    ),
    re.compile(
        r"(?:(?:my|the|our) )?(?!(?:i|you|we|he|she|they|it|this|that)\b)"
        r"(?P<title>[^,.!?]{1,60}?) should be (?:on |at )(?P<new>[^,.!?]{1,30}?) instead[ .!]*"
    ),
)


def plain_change(message: str) -> Change | None:
    """영어 말 전체가 "change A from 2 to 4", "A should be on Friday instead"인지.

    실제 모델은 이 모양을 시킨 일이 없다고 보았다. 말 전체가 이 모양이면 고치라는 말이 분명하다.
    """
    text = " ".join(_plain(message).split())
    m = next((m for p in _EN_CHANGE if (m := p.fullmatch(text))), None)
    return Change(m["title"], m["new"]) if m else None
