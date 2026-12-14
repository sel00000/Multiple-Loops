"""Closed Korean assembly grammar. A parse is a veto constraint, never a model output."""

import re

from .scene import TASKS
from .transfer_cases import CASES

_TRAIN = {
    "pick_place": [
        "블록을 옮겨",
        "큐브를 목표 위치에 놓아 줘",
        "블록을 들어 옮겨",
        "블록을 지정된 곳에 내려놔",
        "큐브를 이동해",
    ],
    "peg_in_hole": [
        "핀을 끼워",
        "사각핀을 홀에 꽂아 줘",
        "핀을 구멍에 넣어",
        "사각 핀을 삽입해",
        "핀을 꽂아",
    ],
    "part_fit": [
        "커넥터를 끼워",
        "플러그를 슬롯에 꽂아",
        "커넥터를 연결해",
        "커넥터를 슬롯에 장착해",
        "플러그를 삽입해",
    ],
    "panel_mount": [
        "패널을 달아",
        "태양광 패널을 장착해",
        "태양전지판을 부착해 줘",
        "패널을 프레임에 조립해",
        "패널을 설치해",
    ],
    "satellite_join": [
        "위성 본체를 결합해",
        "본체를 안착시켜",
        "위성을 도킹해",
        "위성 전체를 올려 줘",
        "본체를 지그에 조립해",
    ],
    "module_dock": [
        "모듈을 도킹해",
        "위성 모듈을 결합해 줘",
        "소형 모듈을 연결해",
        "모듈을 결합부에 안착해",
        "작은 위성 모듈을 장착해",
    ],
    "sensor_insert": [
        "센서를 꽂아",
        "센서 모듈을 장착해",
        "센서를 소켓에 삽입해",
        "센서 모듈을 끼워 줘",
        "센서를 설치해",
    ],
    "pair": [
        "양팔로 두 블록을 끼워",
        "블록 두 개를 동시에 삽입해",
        "두 팔로 블록 한 쌍을 장착해",
        "두 블록을 동시에 소켓에 꽂아",
        "양팔로 블록을 동시에 끼워",
    ],
}
_TEST = {
    "pick_place": "큐브를 집어서 지정 위치에 옮겨 줘",
    "peg_in_hole": "사각 핀을 구멍에 끼워 줘",
    "part_fit": "커넥터를 슬롯에 끼워 줘",
    "panel_mount": "태양광 패널을 틀에 달아 주세요",
    "satellite_join": "위성 본체를 지그 위에 안착시켜 줘",
    "module_dock": "소형 위성 모듈을 도킹 위치에 결합해 줘",
    "sensor_insert": "센서를 소켓에 장착해 줘",
    "pair": "양팔로 두 블록을 동시에 소켓에 끼워 줘",
}
# These layouts have predefined goals. A short description selects an entire
# pattern, not an arbitrary arrangement or a sequence of individual moves.
_LAYOUT = {
    "01": ("블록 네 개를 교차 배치해", "네 큐브를 교차로 재배치해 줘"),
    "02": ("블록으로 4단 탑을 쌓아", "큐브로 4단 탑을 만들어 줘"),
    "03": ("밀집된 두 층 더미를 분리해", "밀집된 2단 더미를 나눠 줘"),
    "04": ("2단 탑 네 쌍을 만들어", "2단 탑 네 쌍을 쌓아 줘"),
    "06": ("24회 버튼 퍼즐을 풀어", "4×6 퍼즐을 24회 눌러 풀어 줘"),
    "07": ("블록 10개를 열로 재배치해", "큐브 10개를 열에 맞춰 옮겨 줘"),
    "08": ("외력 후 블록을 재배치해", "외력으로 흐트러진 블록을 다시 배치해 줘"),
    "12": ("블록으로 웃는 얼굴을 만들어", "큐브 12개로 웃는 얼굴을 그려 줘"),
    "14": ("블록 12개를 격자로 재배치해", "12개 큐브의 격자 배치를 바꿔 줘"),
    "15": ("블록 16개를 격자로 재배치해", "16개 큐브의 격자 배치를 바꿔 줘"),
    "16": ("쌍둥이 탑을 3단으로 쌓아", "블록으로 3단 쌍둥이 탑을 만들어 줘"),
    "17": ("블록으로 계단을 쌓아", "큐브를 3·2·2·1 계단으로 쌓아 줘"),
    "18": ("블록 8개를 3열로 배치해", "큐브 8개로 3열 패턴을 만들어 줘"),
    "19": ("블록 8개를 엇갈리게 놓아", "8개 큐브를 엇갈림 무늬로 배치해 줘"),
    "20": ("무작위 배치의 블록 16개를 정렬해", "16개 무작위 배치를 정리해 줘"),
    "24": ("16개 블록의 모든 위치를 교환해", "큐브 16개 전 위치를 교환해 줘"),
    "27": ("벽돌 피라미드를 쌓아", "큐브로 3층 피라미드를 만들어 줘"),
    "32": ("네 블록의 좌우 간격을 맞춰", "큐브 4개의 좌우 간격을 조정해 줘"),
    "33": ("네 블록을 안쪽으로 모아", "큐브 4개를 안쪽으로 옮겨 줘"),
    "34": ("쌓인 큐브 네 개를 분리해", "쌓인 큐브 4개를 따로 놓아 줘"),
    "35": ("빈칸 패턴으로 블록을 배치해", "8개 큐브로 빈칸 패턴을 만들어 줘"),
    "36": ("혼합색 버튼 퍼즐을 풀어", "4×6 혼합색 퍼즐을 맞춰 줘"),
    "37": ("버튼 색을 전체 반전해", "4×6 퍼즐의 색을 전체 반전해 줘"),
    "38": ("대각선 버튼 퍼즐을 풀어", "4×6 퍼즐을 대각선 형태로 맞춰 줘"),
    "41": ("버튼을 자유롭게 눌러", "버튼 자유 누르기를 실행해 줘"),
    "W0": ("블록 이동 경로 후보를 비교해", "경로 후보를 서로 비교해 줘"),
}


def phrases() -> dict[str, list[str]]:
    examples = {k: list(v) for k, v in _TRAIN.items()}
    for k, task in TASKS.items():
        examples[k].append(task.prompt)
    for code, case in CASES.items():
        examples["case:" + code] = [_LAYOUT[code][0], case.title + " 실행해", case.title + " 해 줘"]
    return examples


def held_out() -> dict[str, str]:
    return {**_TEST, **{"case:" + code: v[1] for code, v in _LAYOUT.items()}}


# Noun, permissible destination, action lemmas. A mismatch in any field
# rejects the clause even when the language model recognizes the noun.
_INSERT = "끼우 꽂 넣 삽입하"
_MOUNT = "달 부착하 장착하 설치하 조립하"
_DOCK = "도킹하 결합하 안착하 안착시키 조립하 연결하"
_SKILLS = {
    "pick_place": (
        "블록|블럭|큐브",
        "(?:표시된|표시|지정된|지정|목표)(?:위치|곳|지점|위)|목표",
        "놓 내려놓 두 올리 옮기 이동하 배치하",
    ),
    "peg_in_hole": (
        "(?:정사각형|사각형|사각|네모난|네모)?핀",
        "(?:사각형|사각)?(?:홀|구멍)",
        _INSERT,
    ),
    "part_fit": (
        "커넥터|커넥타|플러그",
        "(?:빈|직사각형|직사각)?슬롯",
        _INSERT + " 연결하 장착하 결합하",
    ),
    "panel_mount": (
        "(?:태양광|태양전지)?패널|태양전지판|태양광판",
        "프레임|틀",
        _MOUNT + " 안착시키",
    ),
    "satellite_join": (
        "(?:위성)?본체|위성(?:전체)?",
        "(?:상단의)?(?:결합)?지그|상단|윗면|위",
        _DOCK + " 올리",
    ),
    "module_dock": ("(?:소형|작은)?(?:위성)?모듈", "결합부|도킹위치|도킹부", _DOCK + " 장착하"),
    "sensor_insert": ("센서(?:모듈)?", "소켓", _INSERT + " 설치하 장착하"),
    "pair": (
        "(?:두|2)(?:개의)?(?:블록|블럭)|(?:블록|블럭)(?:두개|2개|한쌍)?",
        "(?:각각의|각|두|양쪽)?(?:사각형|사각)?소켓",
        _INSERT + " 장착하",
    ),
}
# Dictionary stem -> request, completed modifier, imperative, polite command.
_FORMS = {
    "끼우": ("끼워", "끼운", "끼워라", "끼우세요"),
    "꽂": ("꽂아", "꽂은", "꽂아라", "꽂으세요"),
    "넣": ("넣어", "넣은", "넣어라", "넣으세요"),
    "달": ("달아", "단", "달아라", "다세요"),
    "안착시키": ("안착시켜", "안착시킨", "안착시켜라", "안착시키세요"),
    "놓": ("놓아|놔", "놓은", "놔라", "놓으세요"),
    "내려놓": ("내려놓아|내려놔", "내려놓은", "내려놔라", "내려놓으세요"),
    "두": ("둬", "둔", "둬라", "두세요"),
    "올리": ("올려", "올린", "올려라", "올리세요"),
    "옮기": ("옮겨", "옮긴", "옮겨라", "옮기세요"),
}
_POLITE = r"(?:주세요|주십시오|줘요?|줄래요?|주라|주시겠어요|주실래요|주시기바랍니다)?"
_FIRST = r"(?:우선|맨먼저|제일먼저|먼저|처음으로)"
_LAST = r"(?:마지막으로|맨마지막에|끝으로)"
_ORDER = rf"(?:{_FIRST}|{_LAST})?"
_DUAL = r"(?:(?:V|브이)자(?:형)?)?(?:양팔(?:을사용해|로)|두팔로|양쪽팔로)"
_SYNC = r"(?:동시에|한꺼번에|함께)"
_A = r"A(?:위성)?(?:쪽)?(?:에있는|에달린|의|에서)?"
_B = r"B(?:위성)?(?:의)?"
_PICK = r"(?:(?:통째로)?(?:집어|잡아|들어|꺼내)(?:서)?)?"
_QUALITY = r"(?:맞춰|정확히|조심스럽게|조심히|끝까지|단단히|잘)?"


def _endings(lemmas):
    endings = {"before": [], "then": [], "end": []}
    for stem in lemmas.split():
        if stem.endswith("하"):
            root = stem[:-1]
            request, past, imperative, polite = (
                root + suffix for suffix in ("해", "한", "하라", "하세요")
            )
        else:
            request, past, imperative, polite = _FORMS[stem]
        endings["before"].append(stem + "기전에?")
        endings["then"].extend(
            [stem + "고(?:나서|나면)?", past + "(?:다음|뒤|후)에?", f"(?:{request})주고"]
        )
        endings["end"].extend([imperative, polite, f"(?:{request}){_POLITE}"])
    return "|".join(f"(?P<{mode}>{'|'.join(forms)})" for mode, forms in endings.items())


def _grammar(key, noun, target, lemmas):
    prefix = _ORDER + _QUALITY
    if key == "pair":
        prefix += rf"{_DUAL}?{_SYNC}?"
        sync = _SYNC + "?"
    else:
        prefix += rf"(?:{_A})?(?:B(?:위성)?(?:으)?로)?"
        sync = ""
    obj = rf"(?:{noun})(?:을|를|도|은|는)?"
    location = "안?" if key in {"pair", "peg_in_hole", "part_fit", "sensor_insert"} else "위?"
    destination = rf"(?:(?:{_B})?(?:{target}){location}(?:에|으로|로)|B(?:위성)?(?:에|으로|로))?"
    body = prefix + obj + _ORDER + _PICK + sync + destination + sync + _ORDER + _QUALITY
    return re.compile(body + "(?:" + _endings(lemmas) + ")")


_GRAMMARS = {key: _grammar(key, *fields) for key, fields in _SKILLS.items()}

# Layout grammar separates counts, shape and allowed actions. All three
# must agree. E.g. both grid sizes share the same shape and verb grammar.
_BLOCK = r"(?:블록|큐브)"
_BUILD = r"(?:만들어|쌓아|세워)"
_PLACE = r"(?:(?:다시|재)?배치해|놓아|옮겨|정렬해|정리해)"
_BUTTONS = r"(?:4×6)?(?:버튼)?퍼즐"
_SOLVE = r"(?:풀어|맞춰)"


def _count(n):
    return rf"(?:{n}(?:개(?:의)?)?{_BLOCK}|{_BLOCK}{n}개)"


def _grid(n):
    return _count(n) + rf"(?:를격자로{_PLACE}|의격자배치를바꿔)"


_PATTERNS = {
    "01": _count(4) + "를교차(?:로)?" + _PLACE,
    "02": rf"(?:{_BLOCK}으?로)?4단탑을{_BUILD}",
    "03": r"밀집된2(?:층|단)더미를(?:분리해|나눠)",
    "04": r"2단탑4쌍을" + _BUILD,
    "06": rf"(?:24회{_BUTTONS}을|{_BUTTONS}을24회눌러){_SOLVE}",
    "07": _count(10) + "를열(?:로|에맞춰)" + _PLACE,
    "08": r"외력(?:후|으로흐트러진)" + _BLOCK + "을" + _PLACE,
    "12": rf"(?:(?:{_BLOCK}|{_count(12)})으?로)?웃는얼굴을(?:만들어|그려)",
    "14": _grid(12),
    "15": _grid(16),
    "16": rf"(?:{_BLOCK}으?로)?(?:쌍둥이탑을3단으로|3단쌍둥이탑을){_BUILD}",
    "17": rf"(?:{_BLOCK}(?:으?로|를))?(?:3·2·2·1)?계단(?:을|으로){_BUILD}",
    "18": _count(8) + rf"(?:를3열로{_PLACE}|로3열패턴을만들어)",
    "19": _count(8) + "를엇갈(?:리게|림무늬로)" + _PLACE,
    "20": rf"(?:무작위배치의{_count(16)}를|16개무작위배치를){_PLACE}",
    "24": _count(16) + "(?:의)?(?:모든|전)위치를교환해",
    "27": rf"(?:벽돌|{_BLOCK}으?로)?(?:3층|3단)?피라미드를{_BUILD}",
    "32": _count(4) + "의좌우간격을(?:맞춰|조정해)",
    "33": _count(4) + rf"(?:을|를)안쪽으로(?:모아|{_PLACE})",
    "34": "쌓인" + _count(4) + "를(?:분리해|따로놓아)",
    "35": rf"(?:빈칸패턴으로{_BLOCK}을{_PLACE}|{_count(8)}로빈칸패턴을만들어)",
    "36": rf"(?:4×6)?혼합색{_BUTTONS}을{_SOLVE}",
    "37": rf"(?:버튼|{_BUTTONS}의)색을전체반전해",
    "38": rf"(?:대각선{_BUTTONS}을|{_BUTTONS}을대각선형태로){_SOLVE}",
    "41": "버튼(?:을자유롭게눌러|자유누르기를실행해)",
    "W0": rf"(?:{_BLOCK}이동)?경로후보를(?:서로)?비교해",
}


def _layout(text):
    normalized = text.replace("네", "4").replace("두층", "2층").replace("4x6", "4×6")
    for code, pattern in _PATTERNS.items():
        title = re.escape(CASES[code].title.replace(" ", ""))
        if re.fullmatch(f"{title}(?:실행)?해{_POLITE}", text) or re.fullmatch(
            f"{pattern}{_POLITE}", normalized
        ):
            return "case:" + code
    return None


def parse(prompt: str) -> list[tuple[str, str]]:
    """Consume every character before authorizing any step. Keep original clause text."""
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
        raise ValueError("invalid instruction")
    raw = prompt.strip().rstrip(".!。！").rstrip()
    offsets = [i for i, c in enumerate(raw) if not c.isspace()]
    text = "".join(raw[i] for i in offsets).translate(str.maketrans("abv", "ABV"))
    case = _layout(text)
    if case:
        return [(case, raw)]
    steps = []
    reverse = False
    pos = 0
    while pos < len(text):
        segment = text[pos:]
        matches = []
        for key, pattern in _GRAMMARS.items():
            match = pattern.match(segment)
            if match:
                matches.append((key, match.lastgroup, match.end()))
            if not steps and key != "pair":
                before = re.match(f"(?:{_SKILLS[key][0]})보다먼저", segment)
                if before:
                    matches.append((key, "before", before.end()))
        if len(matches) != 1:
            raise ValueError("unsupported or ambiguous clause")
        key, mode, length = matches[0]
        piece = segment[:length]
        if re.findall("[AB]", piece) not in ([], ["A", "B"]):
            raise ValueError("unsupported direction")
        if key == "pair":
            count = re.search(
                "두블록|2블록|개의블록|블록(?:두개|2개|한쌍)", piece.replace("블럭", "블록")
            )
            if not (re.search(_DUAL, piece) or re.search(_SYNC, piece)) or (
                not count and not (re.search(_DUAL, piece) and re.search(_SYNC, piece))
            ):
                raise ValueError("unclear bimanual action")
        if any(k == key for k, _ in steps):
            raise ValueError("duplicate action")
        if len(re.findall(rf"{_FIRST}|{_LAST}", piece)) > 1:
            raise ValueError("conflicting order")
        if mode == "before":
            if steps or re.search(_FIRST, piece.replace("보다먼저", "")):
                raise ValueError("ambiguous order")
            reverse = True
        if steps and not reverse and re.search(_FIRST, piece):
            raise ValueError("conflicting order")
        if (pos + length < len(text) or reverse) and re.search(_LAST, piece):
            raise ValueError("conflicting order")
        steps.append((key, raw[offsets[pos] : offsets[pos + length - 1] + 1]))
        pos += length
        if pos == len(text):
            if mode != "end":
                raise ValueError("unfinished instruction")
            break
        separator = re.match(
            r"[,，.。!！;]?(?:그리고|이어서|그다음(?:에)?|다음에|그후에?|그뒤에?)?", text[pos:]
        )
        if reverse and (len(steps) > 1 or separator.group() not in ("", ",", "，")):
            raise ValueError("ambiguous precedence")
        if not separator.end() and mode == "end":
            raise ValueError("ambiguous sequence")
        pos += separator.end()
        if pos == len(text):
            raise ValueError("missing next action")
    if not steps or (len(steps) > 1 and any(k == "pair" for k, _ in steps)):
        raise ValueError("empty or incompatible workcells")
    return steps[::-1] if reverse else steps
