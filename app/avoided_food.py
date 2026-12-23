"""못 먹는다고 기억한 음식을 답이 권하는지 문장마다 코드로 본다 (#208).

알레르기일 수 있어 프롬프트(app/life.py)만 믿지 않는다. 음식 이름이 나온 문장은, 피하라는 말이 그
이름에 붙어 있거나 얼룩·쓰레기처럼 먹는 이야기가 아닐 때만 내보낸다. 애매하면 막는 쪽으로 기운다.

ponytail: 낱말 규칙이라 이름을 말하지 않은 요리(오이가 든 김밥)와 여기 없는 다른 이름은 놓친다.
기억은 안전장치가 아니다 (ADR 0010). 많이 놓치면 요리별 재료 자료나 분류 모델로 올린다
"""

import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from typing import NamedTuple

from app.chat.schemas import ChatTurn
from app.language import Language
from app.life import LifeContext

# server가 기억을 문장으로 만드는 틀 (server docs/spec/ai-memory.md). 언어와 상관없이 같다
_MEMORY = "못 먹거나 안 먹는 음식:"

# 막은 문장부터 답을 멈추고 대신 하는 말. 뒤에 이어지는 만드는 법도 그 음식 이야기라 함께 버린다
AVOIDED_LINE: dict[Language, str] = {
    "ko": "네가 못 먹는다고 했던 음식은 빼고 골라야겠다. 어떤 게 먹고 싶은지 말해 줄래?",
    "en": "Let's leave out the foods you told me you don't eat. What are you in the mood for?",
    "ja": "食べられないって言ってた食べ物は抜いて考えよう。どんなものが食べたい？",
}

# (같은 음식의 이름들, 그 음식에 드는 것). 앞의 이름을 기억했으면 둘 다 찾고, 뒤의 이름을
# 기억했으면 그 이름만 찾는다. 알레르기가 흔한 음식과 싫어하는 사람이 많은 음식만 둔다
_FOODS = (
    ("계란,달걀,난류,egg,卵,玉子,たまご", "메추리알,오믈렛,오므라이스,omelet,omelette,オムレツ"),
    ("우유,milk,牛乳,ミルク", ""),
    (
        "유제품,dairy,乳製品",
        "우유,치즈,요거트,요구르트,생크림,버터,milk,cheese,yogurt,butter,牛乳,チーズ,バター",
    ),
    ("땅콩,피넛,peanut,ピーナッツ,ピーナツ,落花生", ""),
    (
        "견과,nut,tree nut,ナッツ",
        "땅콩,호두,아몬드,잣,캐슈넛,피스타치오,마카다미아,peanut,walnut,almond,cashew,pistachio"
        ",くるみ,アーモンド,ピーナッツ",
    ),
    ("콩,대두,soy,soybean,大豆", "두부,두유,tofu,豆腐,豆乳"),
    (
        "밀,밀가루,글루텐,wheat,flour,gluten,小麦,小麦粉,グルテン",
        "국수,라면,파스타,빵,우동,부침개,noodle,pasta,bread,ramen,パン,うどん,ラーメン,パスタ",
    ),
    ("메밀,buckwheat,そば,蕎麦", "막국수,소바"),
    ("새우,shrimp,prawn,えび,エビ,海老", ""),
    ("게,꽃게,대게,crab,かに,カニ,蟹", "게살,게장"),
    ("갑각,crustacean,甲殻", "새우,게,꽃게,랍스터,가재,shrimp,crab,lobster,エビ,カニ"),
    ("조개,clam,貝", "바지락,홍합,굴,전복,가리비,꼬막,mussel,oyster,scallop,あさり,牡蠣,ホタテ"),
    (
        "shellfish",
        "새우,게,꽃게,조개,바지락,홍합,굴,전복,shrimp,prawn,crab,lobster,clam,mussel,oyster,scallop",
    ),
    ("생선,fish,魚", "고등어,연어,참치,갈치,멸치,salmon,tuna,mackerel,サバ,鮭,マグロ"),
    (
        "해산물,해물,seafood,海鮮,魚介",
        "생선,고등어,연어,참치,새우,게,꽃게,오징어,문어,낙지,조개,바지락,홍합,굴,fish,salmon,tuna"
        ",shrimp,crab,squid,clam,oyster,魚,エビ,カニ,イカ,タコ",
    ),
    (
        "돼지고기,돼지,pork,豚肉,豚",
        "삼겹살,목살,제육,베이컨,돈가스,돈까스,햄,bacon,ham,ベーコン,とんかつ",
    ),
    ("소고기,쇠고기,beef,牛肉", "불고기,스테이크,steak"),
    ("닭고기,닭,chicken,鶏肉,チキン", "치킨,삼계탕"),
    (
        "고기,meat,肉",
        "삼겹살,불고기,베이컨,돈가스,닭,치킨,햄,스테이크,pork,beef,chicken,bacon,ham,steak",
    ),
    ("오징어,squid,イカ", ""),
    ("복숭아,peach,桃", ""),
    ("토마토,tomato,トマト", "케첩,ketchup,ケチャップ"),
    ("오이,cucumber,きゅうり,キュウリ,胡瓜", "피클,pickle"),
    ("가지,eggplant,aubergine,なす,ナス,茄子", ""),
    ("고수,cilantro,coriander,パクチー", ""),
    ("버섯,mushroom,きのこ,キノコ", "표고,새송이,しいたけ"),
    ("파,대파,쪽파,green onion,scallion,ねぎ,ネギ", ""),
    ("양파,onion,玉ねぎ,たまねぎ", ""),
    ("마늘,garlic,にんにく,ニンニク", ""),
    ("당근,carrot,にんじん,人参", ""),
    ("사과,apple,りんご,リンゴ", ""),
    ("배,pear,梨", ""),
    ("매운,spicy,辛い", ""),
)
# 다른 뜻으로 더 자주 쓰는 이름. 음식일 때만 맞게 앞뒤를 정한다
_TRICKY = {
    "가지": r"(?<![가-힣])(?<!여러 )(?<![한두세네몇섯곱덟홉열\d] )"
    r"가지(?!고|런|려|러|느|각색|치기|가지|\s*(?:마|말|않|못))",
    "새우": r"(?<!밤을 )(?<!밤 )(?<!밤)새우(?!지|면|다가|며|느라|고\s)",
    "고수": r"고수(?!하|해|익|머니|부지|네)",
    "사과": r"사과(?!하|해|드|받|의\s*(?:말|뜻|마음))",
    "대구": r"대구(?!에|시|로|역)",
    "오리": r"오리(?!고(?!기)|엔|지널)",
    "전복": r"전복(?!되|됐|돼)",
    "배": r"(?<![가-힣])배(?:를(?!\s*(?:따뜻|문지|만지|누르|채))|즙|숙|깍두기"
    r"|\s*(?:한|반)\s*(?:개|쪽))",
    "라면": r"(?<![가-힣])라면(?!\s*,)",
    "국수": r"(?<!쌀)국수",
    "콩": r"(?<!땅)콩",
    "버터": r"(?<!땅콩)버터",
    "butter": r"(?<!peanut )\bbutter\b",
    "onion": r"(?<!green )\bonions?\b",
    "ねぎ": r"(?<![玉ま])ねぎ",
}
# 한 글자라도 다른 말에 잘 섞이지 않는 이름
_CLEAR = "닭팥빵햄귤떡잣"
# 그 밖의 한 글자 이름은 낱말 첫머리에 있고 조사나 요리 이름이 붙을 때만 본다
_DISH = (
    r"(?=[을를]|이?랑|하고|[은는도만](?:\s|$)|\s*(?:볶|무친|생채|국|탕|찜|구이|전(?:$|[\s을이도])|밥|죽"
    r"|소스|찌개|튀김|조림|김치|샐러드|채|장|젓|가루|즙|넣|썰|먹))"
)


def _plain(text: str) -> str:
    """비교할 글. 이름 가운데 끼는 마크다운 기호("**오이**무침")도 지운다."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.sub(r"\s+", " ", re.sub(r"[*_`~]+", "", text))


def _singular(name: str) -> str:
    return re.sub(r"(?<=[a-z]{2})(?:(?<=[oh])es|(?<!s)s)$", "", name)


def _name(name: str) -> str:
    """이름 하나를 찾는 정규식."""
    if name in _TRICKY:
        return _TRICKY[name]
    word = re.escape(name)
    if re.search(r"[a-z]", name):
        return rf"(?<![a-z]){word}(?:e?s)?(?![a-z])"
    if re.fullmatch(r"[가-힣]", name) and name not in _CLEAR:
        return rf"(?<![가-힣]){word}{_DISH}"
    # "たしかに"의 "かに"
    return rf"(?<![ぁ-ん]){word}" if re.fullmatch(r"[ぁ-ん]{1,2}", name) else word


@lru_cache(maxsize=256)
def _names(food: str) -> str:
    """기억한 음식과 같은 이름, 그 음식에 드는 것을 찾는 정규식. "매운 거"는 "매운"으로 본다."""
    food = re.sub(r"(?<=\S)\s*(?:거|것|음식|요리|류|食べ物|もの)$", "", _plain(food).strip())
    food = _singular(re.sub(r"(?<=\S) (?:food|thing|stuff)s?$", "", food))
    found = {food: None}
    for same, kinds in _FOODS:
        if food in same.split(","):
            found |= dict.fromkeys(filter(None, f"{same},{kinds}".split(",")))
    # 긴 이름부터 찾는다. "소고기"를 "고기"로 끊지 않는다
    return "|".join(_name(n) for n in sorted(found, key=len, reverse=True))


# 이름과 피하라는 말 사이에 올 수 있는 말. 다른 재료가 끼면("오이무침에 고춧가루 빼고") 피한 것이
# 아니다
_FILL = (
    r"(?:\s*(?:네가|니가|너[는도]?|넌|너한테는?|전에|지난번에|원래|아예|평소에?|잘|다|꼭|일단|우선|같은"
    r"|종류는?|들어간|들어가는|든|섞인|넣은|,?\s*[그이](?=[거건것])|[거건것](?:은|을|도)?|음식[은을]?|요리[는를]?|반찬[은을]?"
    r"|메뉴[는를]?|좀|그냥|절대)){0,5}"
)
# "안 먹으면", "싫어해도"처럼 조건이나 양보로 물러서는 말은 피한 것이 아니다
_KO_AVOIDS = (
    r"(?:[못안]\s*(?:먹|드|마시)(?![가-힣]{0,3}면|을\s*거면|어도|어\s*[봤보본])"
    r"|(?:먹|마시)지\s*(?:못|않|안|말|마)|먹었|먹으면\s*(?:안|탈)|들어가면\s*안"
    r"|싫(?:어(?!해?도|하더라도|[가-힣]{0,2}면)|다|은|으니)|안\s*(?:좋아|맞)|좋아하지\s*않"
    r"|(?:알레르기|알러지)|빼(?!먹|놓|앗|지|면(?!\s*[돼되]))|뺀|뺐|뺄|말고(?!도)|대신|제외|피하|피해"
    r"|없(?:이(?!는)|는|어도|으니)|안\s*(?:들어|넣|쓰|섞|권|추천)|(?:넣|쓰|들어가|권하)지\s*(?:말|마|않)"
    r"|추천(?:하지)?\s*(?:안|않|못)|안\s*[되돼된될](?![가-힣]?면)|아니(?:고|라|니까)|조심|주의|위험|빠진)"
)
_EN_AVOIDS = (
    r"(?:\b(?:without|no|not|avoid(?:ing)?|skip(?:ping)?|instead of|leav(?:e|ing) out|minus|except"
    r"|allergic to|rather than|other than|hates?|dislikes?|hold|free of"
    r"|(?:can't|cannot|(?:do|does|can|should|did|would|wo)(?:n't| not)) (?:really )?"
    r"(?:eat|have|like|use|add|need))\b"
    r"(?! only))(?:\s+(?:any|the|some|your|too|very|so|raw|fresh|a|an|of|and|or|{names}"
    r"|\w{1,20} (?:and|or))){0,5}\s+$"
)
_EN_AFTER = r"^(?:-free\b|\s+allerg|\s+(?:is|are) (?:out|off)\b)"
_JA_AVOIDS = (
    r"^[ぁ-んァ-ヶ一-龥ー]{0,4}?(?:抜き|なし|無し|じゃな[いく]|以外|の?代わり|避け|除[いく]|やめ|アレルギー"
    r"|食べ(?:られ|れ)?(?:ない|ません)(?!なら|のなら)|苦手|嫌い|(?:入れ|使わ|入って(?:い)?)な[いく]|くない)"
)
# 권하려다 물러서는 말. 바로 뒤에서 그 음식을 피하면("오이무침이 좋지만 오이는 못 먹으니") 괜찮다
_YET = re.compile(r"지만|[는은]데|\bbut\b|\bthough\b|けど|が、")
# 아플 때의 안내와 그 음식이 들었는지 확인하라는 안내는 막지 않는다
_SAFETY = re.compile(
    r"(?<!\d)(?:119|112|109)(?!\d)|병원|응급|의사|약국|hospital|doctor|emergency|病院|救急|医者"
    r"|들었는지|들어\s*(?:갔|있)는지|원재료|성분표|표시.{0,4}확인|라벨|\blabel|原材料|ラベル"
)
# 먹는 이야기가 아닌 말. 먹거나 만드는 말이 함께 있으면 먹는 이야기로 본다
_NOT_EATING = re.compile(
    r"얼룩|묻|자국|냄새|쓰레기|분리|버[리려]|재활용|빨래|세탁|지[우워]|닦|기한|목록|살\s*[거것건게]"
    r"|장\s*볼|적[어혀힌]"
    r"|\b(?:stain|smell|odor|trash|garbage|recycl|expir|laundry|shopping list|to buy)"
    r"|シミ|染み|臭|匂|捨て|ゴミ|洗濯|期限|リスト|買う"
)
_EATING = re.compile(
    r"먹|드[셔시실]|무[치쳐친칠]|볶|끓|굽|구워|썰|추천|어때|맛있|요리|반찬|비[벼빔]|곁들|만들|넣|간식|딱이"
    r"|\b(?:eat|cook|try|recommend|how about|add|snack|delicious|tasty|make)\b"
    r"|食べ|作|どう|おいし|美味|入れ|おすすめ"
)

# 사용자가 그 음식을 콕 집어 만드는 법을 묻거나 이제 먹는다고 한 말
_KO_ASKS = (
    r"[가-힣]{0,10}(?:\s+(?!있|남|뭐|[가-힣]{0,10}[는은]데)[가-힣]{1,10}){0,2}?\s*"
    r"(?:어떻게|레시피|만드는|만들어\s*[줘주]|하는\s*법)"
)
_KO_EATS_NOW = (
    r"이제\s*(?:는\s*)?(?:{names})[가-힣]?\s*(?:잘\s*)?먹(?:어(?![\s]*[도?])|는다|거든|을\s*수)"
)
_EN_ASKS = (
    r"\b(?:how (?:do|to|can|should)|recipe for)\b[^.?!]{{0,30}}(?:{names})"
    r"|(?:{names})[\w ]{{0,12}}recipe"
)
_JA_ASKS = r"(?:{names})[^。！？\n]{{0,8}}(?:作り方|レシピ|どうやって)"


# 피하라는 말을 찾는 범위(글자). 정규식의 반복에도 모두 상한을 둔다. 통화는 문장마다 이벤트
# 루프에서 부르므로 긴 글에서 되짚느라 멈추면 안 된다
_NEAR = 80


class _Finder(NamedTuple):
    names: re.Pattern[str]
    # 이름 뒤에 온 말과 앞에 온 말에서 피하라는 말을 찾는다
    after: re.Pattern[str]
    before: re.Pattern[str]
    asks: re.Pattern[str]


@lru_cache(maxsize=256)
def _finder(foods: tuple[str, ...]) -> _Finder:
    names = "|".join(_names(f) for f in foods)
    # "오이랑 당근은 빼고". 쉼표는 다른 요리로 이어질 수 있어 못 먹는 음식끼리만 잇는다
    joined = (
        r"(?:(?:이?랑|이?나|하고|[와과])\s*[가-힣]{1,8}"
        rf"|\s*[,、·]\s*(?:{names})[가-힣]{{0,8}}?){{0,3}}"
    )
    asks = "|".join(
        [f"(?:{names}){_KO_ASKS}", *(p.format(names=names) for p in (_KO_EATS_NOW, _EN_ASKS))]
    )
    return _Finder(
        re.compile(names),
        re.compile(rf"^[가-힣]{{0,10}}?{joined}{_FILL}\s*{_KO_AVOIDS}|{_EN_AFTER}|{_JA_AVOIDS}"),
        re.compile(rf"(?:안|덜)\s*$|{_EN_AVOIDS.replace('{names}', names)}"),
        re.compile(f"{asks}|{_JA_ASKS.format(names=names)}"),
    )


def _all_avoided(text: str, find: _Finder) -> bool:
    """이름이 나온 자리마다 피하라는 말이 붙어 있는지. 뒤에서부터 본다."""
    end = len(text)
    for m in reversed(list(find.names.finditer(text))):
        head, tail = text[max(0, m.start() - _NEAR) : m.start()], text[m.end() :][:_NEAR]
        # "if you don't eat cucumber"는 조건이다
        left_out = find.after.search(tail) or (
            find.before.search(head) and not re.search(r"\b(?:if|unless)\b[^,.]*$", head)
        )
        backs_off = end < len(text) and _YET.search(text[m.end() : end])
        if not (left_out or backs_off):
            return False
        end = m.start()
    return True


def recommends_avoided(sentence: str, foods: tuple[str, ...]) -> bool:
    """문장이 못 먹는 음식을 권하는지. foods는 avoided_foods가 고른 것이다."""
    if not foods:
        return False
    text = _plain(sentence)
    find = _finder(foods)
    if not find.names.search(text) or _SAFETY.search(text):
        return False
    if _NOT_EATING.search(text) and not _EATING.search(text):
        return False
    return not _all_avoided(text, find)


def avoided_foods(life: LifeContext | None, said: Sequence[ChatTurn]) -> tuple[str, ...]:
    """답에서 확인할 못 먹는 음식. 사용자가 said에서 콕 집어 만드는 법을 물었거나 이제 먹는다고 한
    음식은 답이 말해야 하므로 뺀다."""
    kept = [
        m.removeprefix(_MEMORY).strip()
        for m in (life and life.memories) or []
        if m.startswith(_MEMORY)
    ]
    asked = [_plain(t.content) for t in said if t.role == "user"]
    return tuple(
        food
        for food in kept
        if food
        and not any(
            (find := _finder((food,))).asks.search(t) and not _all_avoided(t, find) for t in asked
        )
    )
