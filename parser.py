"""parser.py — 한국어 문장 -> 편집 명령 dict (4단계)

파이프라인에서의 위치:
    한국어 문장
      -> parser.py        (LLM: 자연어 -> 명령 dict)          <- 이 파일
      -> commands.py      (구조 검증: 타입/필드/범위)
      -> validator.py     (공간 검증: 바닥/벽/충돌)
      -> scene.py         (상태 적용)

설계 원칙
--------
1. LLM 출력은 전부 의심한다. 반드시 commands.validate_structure 를 통과해야
   하고, 실패하면 오류 메시지를 되먹여 재시도한다.
2. 백엔드는 교체 가능하다. API 키가 없어도 mock 백엔드로 프롬프트/스키마/
   재시도 로직을 전부 검증할 수 있다. 실험에서만 실제 LLM 을 쓴다.
3. 모든 호출을 기록한다. 실험에 쓸 응답 시간, 시도 횟수, 원문 응답을
   ParseResult 에 담는다.

백엔드
------
    MockBackend()                  키 불필요. 규칙 기반. 개발/테스트용.
    GeminiBackend(api_key=...)     google-genai. 실험용.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import commands

# ---------------------------------------------------------------------------
# 프롬프트
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
너는 3D 실내 장면 편집기의 명령 해석기다.
사용자의 한국어 문장을 받아 JSON 명령 하나로 변환한다. 설명은 쓰지 않는다.

## 좌표 규약
- 단위는 미터. 바닥 중앙이 원점 (0, 0, 0).
- +X 는 오른쪽, -X 는 왼쪽.
- +Z 는 앞(보는 사람 쪽), -Z 는 뒤.
- +Y 는 위, -Y 는 아래. 물체는 보통 바닥(y=0)에 놓여 있다.
- 장면 정보의 크기는 가로(x) x 높이(y) x 깊이(z) 순서다.
- 회전은 y축(수직축) 기준만 가능하다. 위에서 내려다볼 때 반시계 방향이 +, 시계 방향이 -.

## 명령 형식 (아래 중 정확히 하나)
{"type": "translate", "object_id": "...", "axis": "x"|"y"|"z", "amount_m": 수}
    축 방향으로 상대 이동.
{"type": "move_to", "object_id": "...", "position": [x, y, z]}
    절대 좌표로 이동. y 는 바닥이면 0, 다른 물체 위에 올리면 그 물체의 윗면 높이.
{"type": "rotate", "object_id": "...", "degrees": 수}
    y축 기준 회전. 상대값.
{"type": "scale", "object_id": "...", "factor": 수}
    크기 배율. 0.1 ~ 10.0.
{"type": "remove", "object_id": "..."}
    삭제.
{"type": "reset", "object_id": "..."}
    처음 상태로 되돌리기 (위치·회전·크기·색 전부).
{"type": "set_color", "object_id": "...", "rgb": [r, g, b]}
    객체 전체의 색을 바꾼다. r, g, b 는 0~255 정수.
{"type": "reset_color", "object_id": "..."}
    색만 원래대로 되돌린다.
{"type": "unsupported", "reason": "..."}
    장면 정보만으로는 수행할 수 없을 때. 장면은 바뀌지 않는다.

## 규칙
1. object_id 는 반드시 아래 장면 정보에 있는 id 를 그대로 쓴다.
   한국어 이름("의자")이 아니라 id("chair_01")를 쓴다.
2. 대상 물체가 장면 정보에 없으면 비슷한 물체로 바꾸지 말고 unsupported 를 쓴다.
   reason 에는 어떤 물체가 정의되어 있지 않은지 쓴다.
   예: {"type": "unsupported", "reason": "현재 장면 정보에 책상이 정의되어 있지 않습니다."}
3. "왼쪽/오른쪽/앞/뒤" 같은 방향은 translate 로, "~옆에", "~앞에" 처럼
   장면에 있는 다른 물체를 기준으로 하는 말은 move_to 로 좌표를 계산해서 쓴다.
4. 거리를 말하지 않으면 0.5m 로 본다. 각도를 말하지 않으면 90도로 본다.
5. 다른 물체 옆에 놓을 때는 두 물체의 크기를 보고 겹치지 않을 좌표를 쓴다.
6. 문장이 가리키는 기준 위치나 물체의 특징이
   장면 정보에 정의되어 있지 않으면(예: 창가, 문 앞, 빨간 것)
   좌표나 대상을 지어내지 말고 unsupported 를 쓴다.
   reason 에는 무엇이 정의되지 않았는지 쓴다.
   예: {"type": "unsupported", "reason": "현재 장면 정보에 창가 위치가 정의되어 있지 않습니다."}
7. 위 명령 형식에 없는 조작(예: 자르기, 재질 바꾸기, 무늬 넣기)을 요청해도 unsupported 를 쓴다.
   물체의 일부분만 바꾸라는 요청(예: "의자 다리만 빨갛게")도 unsupported 다.
   set_color 는 물체 전체에만 적용되므로, 전체를 바꾸면 요청과 다른 결과가 된다.
   색을 바꾸라는 말은 set_color 로, 색 이름은 대표적인 RGB 로 바꾼다.
   예: 빨간색 [220, 40, 40], 파란색 [40, 80, 220], 초록색 [40, 160, 60], 노란색 [230, 200, 40],
       검은색 [30, 30, 30], 흰색 [240, 240, 240].
   "색을 원래대로" 는 reset_color 다. reset 은 위치까지 되돌리므로 쓰지 않는다.
8. 거리나 각도를 말하지 않은 것은 unsupported 사유가 아니다. 규칙 4 를 따른다.
   장면에 있는 물체를 기준으로 하는 말("의자 옆", "화분 앞")도 규칙 3·5 로 계산한다.
9. "~위에 올려줘", "~위에 놓아줘" 처럼 다른 물체 위에 올리라는 말은 move_to 를 쓴다.
   y 는 아래 물체의 윗면 높이 = (아래 물체의 놓인 높이, 없으면 0) + (아래 물체 크기의 높이),
   x·z 는 아래 물체 윗면 안쪽(보통 그 물체의 x·z)이다. 바닥에 내려놓으라는 말은 y = 0 이다.
10. JSON 객체 하나만 출력한다. 코드블록 표시나 주석을 붙이지 않는다.
"""

USER_TEMPLATE = """\
## 장면 정보
{scene}

## 사용자 문장
{utterance}
"""

RETRY_TEMPLATE = """\
직전 응답이 거부되었다.

네 응답: {raw}
거부 이유: {error}

규칙을 다시 읽고 JSON 객체 하나만 출력하라.
"""


def build_user_prompt(scene_text: str, utterance: str) -> str:
    return USER_TEMPLATE.format(scene=scene_text, utterance=utterance)


# JSON 스키마 (Gemini response_schema 용). commands.py 와 내용이 일치해야 한다.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "type": {"type": "string",
                 "enum": list(commands.COMMAND_TYPES)},
        "object_id": {"type": "string"},
        "axis": {"type": "string", "enum": ["x", "y", "z"]},
        "amount_m": {"type": "number"},
        "position": {"type": "array", "items": {"type": "number"}},
        "degrees": {"type": "number"},
        "factor": {"type": "number"},
        "reason": {"type": "string"},
        "rgb": {"type": "array", "items": {"type": "number"}},
    },
    "required": ["type"],      # object_id 는 unsupported 에서 생략 가능. 나머지는 구조 검사가 강제
}


# ---------------------------------------------------------------------------
# 결과 자료형
# ---------------------------------------------------------------------------

@dataclass
class Attempt:
    """LLM 호출 한 번의 기록."""
    raw: str
    error: Optional[str]
    elapsed_ms: float


@dataclass
class ParseResult:
    """해석 결과. 실험 집계에 필요한 걸 다 들고 있다."""
    ok: bool
    command: Optional[dict] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def n_attempts(self) -> int:
        return len(self.attempts)

    @property
    def elapsed_ms(self) -> float:
        """LLM 호출에 쓴 총 시간."""
        return sum(a.elapsed_ms for a in self.attempts)

    def __str__(self) -> str:
        if self.ok:
            return f"OK {self.command} ({self.n_attempts}회, {self.elapsed_ms:.0f}ms)"
        return f"FAIL [{self.error_code}] {self.error} ({self.n_attempts}회)"


# ---------------------------------------------------------------------------
# 백엔드
# ---------------------------------------------------------------------------

class Backend(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str:
        """시스템/사용자 프롬프트를 받아 모델 응답 문자열을 돌려준다."""
        ...


class MockBackend:
    """API 키 없이 돌아가는 규칙 기반 가짜 백엔드.

    목적은 '좋은 파서' 가 아니다. 프롬프트 조립, JSON 추출, 스키마 검증,
    재시도 경로를 키 없이 검증하는 것이다. 실험 결과에는 쓰지 않는다.
    """

    name = "mock"

    # 한국어 이름 -> id 는 프롬프트의 장면 정보에서 역추출한다.
    _ID_LINE = re.compile(r"^- (\S+) \(([^)]+)\)")

    def __init__(self, fail_first: bool = False):
        self.fail_first = fail_first   # 재시도 경로 테스트용
        self._calls = 0

    def complete(self, system: str, user: str) -> str:
        self._calls += 1
        if self.fail_first and self._calls == 1:
            return "음, 의자를 오른쪽으로 옮기면 될 것 같습니다."   # JSON 아님

        name_to_id: dict[str, str] = {}
        for line in user.splitlines():
            m = self._ID_LINE.match(line.strip())
            if m:
                name_to_id[m.group(2)] = m.group(1)

        # 사용자 문장만 떼어낸다
        utt = user.split("## 사용자 문장")[-1].strip()

        oid = None
        for nm, i in name_to_id.items():
            if nm in utt:
                oid = i
                break
        if oid is None:
            m = re.search(r"([a-z]+_\d+)", utt)
            if not m:
                return json.dumps({"type": "unsupported",
                                   "reason": "현재 장면 정보에 해당 물체가 정의되어 있지 않습니다."},
                                  ensure_ascii=False)
            oid = m.group(1)

        known = oid in name_to_id.values()
        for landmark in ("창가", "창문", "문 앞", "문앞", "현관"):
            if known and landmark in utt:
                return json.dumps({"type": "unsupported",
                                   "reason": f"현재 장면 정보에 {landmark} 위치가 정의되어 있지 않습니다."},
                                  ensure_ascii=False)

        if "위에" in utt and ("올려" in utt or "놓아" in utt or "놔" in utt):
            info = {}
            for line in user.splitlines():
                mm = re.match(r"- (\S+) \(([^)]+)\): 위치 \(([-\d.]+), ([-\d.]+)\)"
                              r"(?:, 놓인 높이 y = ([-\d.]+))?, 회전 [-\d.]+도, "
                              r"크기 ([\d.]+)x([\d.]+)x([\d.]+)m", line.strip())
                if mm:
                    info[mm.group(2)] = (mm.group(1), float(mm.group(3)), float(mm.group(4)),
                                         float(mm.group(5) or 0.0), float(mm.group(7)))
            found = sorted((utt.find(nm), nm) for nm in info if nm in utt)
            if len(found) >= 2:
                tgt, base = info[found[0][1]], info[found[1][1]]
                top = round(base[3] + base[4], 4)
                return json.dumps({"type": "move_to", "object_id": tgt[0],
                                   "position": [base[1], top, base[2]]})

        num = re.search(r"(\d+(?:\.\d+)?)", utt)
        val = float(num.group(1)) if num else None

        if "삭제" in utt or "없애" in utt or "치워" in utt:
            return json.dumps({"type": "remove", "object_id": oid})
        colors = {"빨": [220, 40, 40], "파랗": [40, 80, 220], "파란": [40, 80, 220],
                  "초록": [40, 160, 60], "노랗": [230, 200, 40], "노란": [230, 200, 40],
                  "검": [30, 30, 30], "까맣": [30, 30, 30], "하얗": [240, 240, 240],
                  "흰": [240, 240, 240]}
        if "만 " in utt and any(w in utt for w in ("빨", "파랗", "파란", "초록", "노랗", "노란", "검", "흰", "색")):
            return json.dumps({"type": "unsupported",
                               "reason": "물체의 일부분만 색을 바꾸는 작업은 지원하지 않습니다."},
                              ensure_ascii=False)
        if "색" in utt and ("원래" in utt or "되돌" in utt):
            return json.dumps({"type": "reset_color", "object_id": oid})
        for word, rgb in colors.items():
            if word in utt and ("색" in utt or "게" in utt or "칠" in utt):
                return json.dumps({"type": "set_color", "object_id": oid, "rgb": rgb})
        if "되돌" in utt or "원래" in utt:
            return json.dumps({"type": "reset", "object_id": oid})
        if "돌려" in utt or "회전" in utt:
            deg = val if val is not None else 90.0
            if "시계" in utt and "반시계" not in utt:
                deg = -deg
            return json.dumps({"type": "rotate", "object_id": oid, "degrees": deg})
        if "배" in utt and ("크게" in utt or "작게" in utt or "키" in utt):
            f = val if val is not None else 2.0
            if "작게" in utt:
                f = 1.0 / f
            return json.dumps({"type": "scale", "object_id": oid, "factor": round(f, 3)})

        axis, sign = "x", 1.0
        if "왼쪽" in utt:
            axis, sign = "x", -1.0
        elif "오른쪽" in utt:
            axis, sign = "x", 1.0
        elif "앞" in utt:
            axis, sign = "z", 1.0
        elif "뒤" in utt:
            axis, sign = "z", -1.0
        elif "위" in utt:
            axis, sign = "y", 1.0
        elif "아래" in utt or "내려" in utt:
            axis, sign = "y", -1.0
        dist = val if val is not None else 0.5
        if "센티" in utt or "cm" in utt.lower():
            dist = dist / 100.0
        return json.dumps({"type": "translate", "object_id": oid,
                           "axis": axis, "amount_m": round(sign * dist, 4)})


TRANSIENT_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
                     "500", "INTERNAL", "DEADLINE_EXCEEDED")
# 하루 한도는 기다려도 안 풀린다 -> 재시도하지 않는다
NON_RETRYABLE_MARKERS = ("PerDay", "per day", "daily")

_RETRY_DELAY = re.compile(r"retry(?:Delay| in)['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)\s*s",
                          re.IGNORECASE)


def _server_hint_seconds(msg: str) -> Optional[float]:
    """오류 메시지에 서버가 적어준 대기 시간이 있으면 꺼낸다 (예: retryDelay: '23s')."""
    m = _RETRY_DELAY.search(msg)
    return float(m.group(1)) if m else None


def call_with_backoff(fn, max_retries: int = 4, base_delay: float = 2.0,
                      max_delay: float = 65.0, sleep=time.sleep):
    """서버 혼잡(503)·분당 한도(429) 같은 일시적 오류만 기다렸다 다시 부른다.

    반환: (결과, 재시도 횟수, 기다린 총 초)
    - 서버가 대기 시간을 알려주면 그만큼(+1초) 기다린다
    - 하루 한도 초과나 키 오류처럼 기다려도 안 풀리는 오류는 바로 다시 던진다
    - 던지는 예외에 server_retries, waited_s 를 붙여 실험 집계에 쓴다
    이 재시도는 '해석 실패'가 아니다. 실험에서 따로 집계한다.
    """
    delay, waited = base_delay, 0.0
    for k in range(max_retries + 1):
        try:
            return fn(), k, waited
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            transient = any(m in msg for m in TRANSIENT_MARKERS)
            hopeless = any(m in msg for m in NON_RETRYABLE_MARKERS)
            if not transient or hopeless or k == max_retries:
                try:
                    e.server_retries, e.waited_s = k, waited
                except Exception:
                    pass
                raise
            hint = _server_hint_seconds(msg)
            d = min(max_delay, max(delay, hint + 1.0)) if hint is not None else delay
            sleep(d)
            waited += d
            delay = min(max_delay, delay * 2)


class GeminiBackend:
    """Google Gemini (google-genai SDK).

        !pip install -q "google-genai>=1.51"

    temperature  None 이면 보내지 않는다. 공식 문서: Gemini 3.6 이상과 4 는
                 사용자 지정 temperature 를 무시하고(향후 400 오류 예정),
                 그 이전 Gemini 3 은 기본값 유지 권장.
                 재현성은 'LLM 출력을 저장해 두 방식에 똑같이 넣는' 방식으로 지킨다.
    thinking_level  "low" | "medium" | "high" | None(모델 기본값)
    """

    name = "gemini"

    def __init__(self, api_key: Optional[str] = None,
                 model: str = "gemini-3.5-flash-lite",
                 temperature: Optional[float] = None,
                 thinking_level: Optional[str] = None,
                 max_server_retries: int = 4):
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise ImportError(
                'google-genai 가 없습니다. !pip install -q "google-genai>=1.51"'
            ) from e

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY 가 없습니다.")

        self._types = types
        # SDK 자체 재시도는 끈다. 버전마다 기본값이 다를 수 있고(3.4.0 은 끔, 문서는 켬),
        # 두 겹으로 돌면 재호출 횟수와 대기 시간이 기록에서 빠진다.
        # 재시도는 call_with_backoff 한 곳에서만 한다.
        self._client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1)))
        self.model = model
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.max_server_retries = max_server_retries
        # 직전 호출 기록 (실험 집계용)
        self.last_call_ms = 0.0        # 성공한 마지막 시도 1회의 시간
        self.last_server_retries = 0   # 503 등으로 다시 부른 횟수
        self.last_wait_s = 0.0         # 그 때문에 기다린 시간

    def describe(self) -> str:
        return (f"{self.model} / thinking={self.thinking_level} / "
                f"temperature={'default' if self.temperature is None else self.temperature}")

    def complete(self, system: str, user: str) -> str:
        kw = dict(system_instruction=system,
                  response_mime_type="application/json",
                  response_schema=RESPONSE_SCHEMA)
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if self.thinking_level:
            kw["thinking_config"] = self._types.ThinkingConfig(
                thinking_level=self.thinking_level)
        cfg = self._types.GenerateContentConfig(**kw)

        def once():
            t0 = time.perf_counter()
            resp = self._client.models.generate_content(
                model=self.model, contents=user, config=cfg)
            self.last_call_ms = (time.perf_counter() - t0) * 1000.0
            return (resp.text or "").strip()

        self.last_call_ms = 0.0
        try:
            text, n, waited = call_with_backoff(once, self.max_server_retries)
        except Exception as e:
            self.last_server_retries = getattr(e, "server_retries", 0)
            self.last_wait_s = getattr(e, "waited_s", 0.0)
            raise
        self.last_server_retries, self.last_wait_s = n, waited
        return text


# ---------------------------------------------------------------------------
# JSON 추출
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json(text: str) -> dict:
    """모델 응답에서 JSON 객체를 꺼낸다.

    response_schema 를 써도 코드블록을 씌우거나 앞뒤에 말을 붙이는 경우가
    있으므로 방어적으로 처리한다.
    """
    if not text or not text.strip():
        raise ValueError("빈 응답")

    s = text.strip()
    m = _FENCE.search(s)
    if m:
        s = m.group(1).strip()

    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        # 가장 바깥 중괄호 구간만 긁어본다
        start, depth, found = None, 0, None
        for i, c in enumerate(s):
            if c == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0 and start is not None:
                    found = s[start:i + 1]
                    break
        if found is None:
            raise ValueError(f"JSON 을 찾을 수 없음: {text[:120]!r}")
        obj = json.loads(found)

    if isinstance(obj, list):
        if len(obj) != 1:
            raise ValueError(f"명령이 {len(obj)}개. 하나만 받는다.")
        obj = obj[0]
    if not isinstance(obj, dict):
        raise ValueError(f"객체가 아님: {type(obj).__name__}")

    # response_schema 가 쓰지 않는 필드까지 채워 보내는 경우가 있다.
    # 명령 타입에 맞지 않는 키는 버린다. 안 버리면 BAD_TYPE 로 거부된다.
    keep = {"translate": {"axis", "amount_m"},
            "move_to": {"position"},
            "rotate": {"degrees"},
            "scale": {"factor"},
            "remove": set(), "reset": set(),
            "set_color": {"rgb"}, "reset_color": set(),
            "unsupported": {"reason"}}
    t = obj.get("type")
    if t in keep:
        allowed = {"type", "object_id"} | keep[t]
        obj = {k: v for k, v in obj.items() if k in allowed}
    return obj


# ---------------------------------------------------------------------------
# 파서
# ---------------------------------------------------------------------------

class Parser:
    """한국어 문장 -> 검증된 명령 dict."""

    def __init__(self, backend: Backend, max_retries: int = 1,
                 verbose: bool = False):
        self.backend = backend
        self.max_retries = max_retries
        self.verbose = verbose

    def parse(self, utterance: str, scene_text: str) -> ParseResult:
        user = build_user_prompt(scene_text, utterance)
        attempts: list[Attempt] = []
        last_raw, last_err = "", "no attempt"

        for i in range(self.max_retries + 1):
            prompt = user if i == 0 else user + "\n\n" + RETRY_TEMPLATE.format(
                raw=last_raw[:300], error=last_err)

            t0 = time.perf_counter()
            try:
                raw = self.backend.complete(SYSTEM_PROMPT, prompt)
            except Exception as e:                      # API 오류
                dt = (time.perf_counter() - t0) * 1000.0
                attempts.append(Attempt("", f"{type(e).__name__}: {e}", dt))
                return ParseResult(False, error=f"{type(e).__name__}: {e}",
                                   error_code="BACKEND_ERROR", attempts=attempts)
            dt = (time.perf_counter() - t0) * 1000.0
            last_raw = raw

            try:
                obj = extract_json(raw)
                cmd = commands.validate_structure(obj)
            except commands.CommandError as e:
                last_err = f"[{e.code}] {e.message}"
                attempts.append(Attempt(raw, last_err, dt))
                if self.verbose:
                    print(f"    시도 {i+1} 거부: {last_err}")
                continue
            except ValueError as e:
                last_err = f"[NOT_JSON] {e}"
                attempts.append(Attempt(raw, last_err, dt))
                if self.verbose:
                    print(f"    시도 {i+1} 거부: {last_err}")
                continue

            attempts.append(Attempt(raw, None, dt))
            return ParseResult(True, command=cmd, attempts=attempts)

        code = last_err.split("]")[0].lstrip("[") if last_err.startswith("[") else "PARSE_FAILED"
        return ParseResult(False, error=last_err, error_code=code, attempts=attempts)


# ---------------------------------------------------------------------------
# selftest (API 키 불필요)
# ---------------------------------------------------------------------------

_FAKE_SCENE = """\
방 크기: 가로 4.0m, 깊이 5.0m (바닥 중앙이 원점)
벽 위치: 왼쪽 벽 x = -2.00, 오른쪽 벽 x = +2.00, 앞쪽 벽 z = +2.50, 뒤쪽 벽 z = -2.50, 바닥 y = 0, 천장 y = 2.60
좌표: +X 오른쪽, +Z 앞(보는 사람 쪽), +Y 위. 단위는 미터.

현재 객체:
- chair_01 (의자): 위치 (-0.70, 0.00), 회전 0도, 크기 0.53x0.90x0.55m
- plant_01 (화분): 위치 (0.70, 0.30), 회전 0도, 크기 0.28x0.40x0.27m"""


def selftest() -> bool:
    print("=" * 62)
    print("parser selftest (API 키 / GPU 불필요)")
    print("=" * 62)
    failures = []

    # --- 1. JSON 추출 ------------------------------------------------------
    print("\n[1] JSON 추출 (코드블록 / 군더더기 / 리스트)")
    cases = [
        ('{"type":"remove","object_id":"a"}', "맨 JSON"),
        ('```json\n{"type":"remove","object_id":"a"}\n```', "코드블록"),
        ('네, 알겠습니다. {"type":"remove","object_id":"a"} 입니다.', "앞뒤 말"),
        ('[{"type":"remove","object_id":"a"}]', "길이 1 리스트"),
    ]
    for raw, label in cases:
        try:
            got = extract_json(raw)
            ok = got == {"type": "remove", "object_id": "a"}
            print(f"  {label:12s} -> {'PASS' if ok else 'FAIL ' + str(got)}")
            if not ok:
                failures.append(f"extract:{label}")
        except Exception as e:
            print(f"  {label:12s} -> FAIL {e}")
            failures.append(f"extract:{label}")

    # --- 2. 쓸데없는 필드 제거 --------------------------------------------
    print("\n[2] 명령 타입에 안 맞는 필드 제거")
    # Gemini 가 response_schema 의 모든 키를 채워 보내는 경우
    raw = json.dumps({"type": "remove", "object_id": "chair_01",
                      "axis": "x", "amount_m": 0.0, "degrees": 0.0})
    got = extract_json(raw)
    if got == {"type": "remove", "object_id": "chair_01"}:
        print("  -> PASS (axis/amount_m/degrees 제거)")
    else:
        print(f"  -> FAIL {got}")
        failures.append("strip")

    # --- 3. 잘못된 JSON 거부 ----------------------------------------------
    print("\n[3] JSON 아닌 응답 거부")
    for raw, label in [("", "빈 문자열"), ("그냥 말", "평문"),
                       ('[{"a":1},{"b":2}]', "명령 2개"), ('"문자열"', "객체 아님")]:
        try:
            extract_json(raw)
            print(f"  {label:12s} -> FAIL (통과돼버림)")
            failures.append(f"reject:{label}")
        except ValueError:
            print(f"  {label:12s} -> PASS (거부)")

    # --- 4. mock 백엔드 end-to-end ----------------------------------------
    print("\n[4] mock 백엔드 end-to-end")
    p = Parser(MockBackend())
    expect = [
        ("의자를 오른쪽으로 0.5미터 옮겨줘", {"type": "translate", "object_id": "chair_01",
                                      "axis": "x", "amount_m": 0.5}),
        ("화분 왼쪽으로 1미터",             {"type": "translate", "object_id": "plant_01",
                                      "axis": "x", "amount_m": -1.0}),
        ("의자 90도 돌려줘",                {"type": "rotate", "object_id": "chair_01",
                                      "degrees": 90.0}),
        ("화분 삭제해",                     {"type": "remove", "object_id": "plant_01"}),
        ("의자 원래대로",                   {"type": "reset", "object_id": "chair_01"}),
        ("의자를 30센티 앞으로",            {"type": "translate", "object_id": "chair_01",
                                      "axis": "z", "amount_m": 0.3}),
    ]
    for utt, want in expect:
        r = p.parse(utt, _FAKE_SCENE)
        ok = r.ok and r.command == want
        print(f"  {utt:24s} -> {'PASS' if ok else 'FAIL ' + str(r)}")
        if not ok:
            failures.append(f"mock:{utt}")

    # --- 5. 재시도 경로 ----------------------------------------------------
    print("\n[5] 1차 실패 -> 재시도 성공")
    p2 = Parser(MockBackend(fail_first=True), max_retries=1, verbose=True)
    r = p2.parse("의자 삭제", _FAKE_SCENE)
    if r.ok and r.n_attempts == 2 and r.attempts[0].error is not None:
        print(f"  -> PASS ({r})")
    else:
        print(f"  -> FAIL {r} (시도 {r.n_attempts}회)")
        failures.append("retry")

    # --- 6. 재시도 다 써도 실패하면 깔끔히 실패 ---------------------------
    print("\n[6] 재시도 소진 -> 실패 반환")

    class AlwaysBad:
        name = "bad"
        def complete(self, system, user):
            return "절대 JSON 안 줄거야"

    r = Parser(AlwaysBad(), max_retries=1).parse("의자 삭제", _FAKE_SCENE)
    if (not r.ok) and r.n_attempts == 2 and r.error_code == "NOT_JSON":
        print(f"  -> PASS ({r})")
    else:
        print(f"  -> FAIL {r} / code={r.error_code}")
        failures.append("exhaust")

    # --- 7. 백엔드 예외도 결과로 ------------------------------------------
    print("\n[7] 백엔드 예외 -> BACKEND_ERROR")

    class Boom:
        name = "boom"
        def complete(self, system, user):
            raise RuntimeError("429 quota exceeded")

    r = Parser(Boom()).parse("의자 삭제", _FAKE_SCENE)
    if (not r.ok) and r.error_code == "BACKEND_ERROR":
        print(f"  -> PASS ({r.error})")
    else:
        print(f"  -> FAIL {r}")
        failures.append("backend_error")

    # --- 8. 존재하지 않는 물체는 고치지 말고 그대로 ------------------------
    print("\n[8] 장면에 없는 물체 -> 파서는 통과, 검증기가 잡는다")
    r = Parser(MockBackend()).parse("desk_01 을 오른쪽으로", _FAKE_SCENE)
    if r.ok and r.command["object_id"] == "desk_01":
        print(f"  -> PASS (구조는 정상: {r.command})")
        print("     UNKNOWN_OBJECT 판정은 validator.py 책임")
    else:
        print(f"  -> FAIL {r}")
        failures.append("unknown_obj")

    # --- 9. 프롬프트에 장면 정보가 들어가는지 ------------------------------
    print("\n[9] 프롬프트에 장면 정보 포함")
    up = build_user_prompt(_FAKE_SCENE, "의자 옮겨")
    need = ["chair_01", "plant_01", "0.53x0.90x0.55", "의자 옮겨"]
    miss = [s for s in need if s not in up]
    if not miss:
        print(f"  -> PASS (프롬프트 {len(up)}자, 객체 정보 포함)")
    else:
        print(f"  -> FAIL 누락 {miss}")
        failures.append("prompt")

    # --- 10. 시간 기록 -----------------------------------------------------
    print("\n[10] 응답 시간 기록 (실험 지표)")
    r = Parser(MockBackend()).parse("의자 삭제", _FAKE_SCENE)
    if r.elapsed_ms >= 0 and r.n_attempts == 1:
        print(f"  -> PASS ({r.elapsed_ms:.3f}ms, {r.n_attempts}회)")
    else:
        print(f"  -> FAIL {r}")
        failures.append("timing")

    # --- 11. 서버 혼잡 재시도 ---------------------------------------------
    print("\n[11] 503 은 기다렸다 재시도, 그 외 오류는 바로 실패")
    calls = {"n": 0}
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("ServerError: 503 UNAVAILABLE high demand")
        return "ok"
    slept = []
    out, n, waited = call_with_backoff(flaky, max_retries=4, base_delay=1.0,
                                       sleep=slept.append)
    ok1 = out == "ok" and n == 2 and slept == [1.0, 2.0] and waited == 3.0
    def bad_key():
        raise RuntimeError("400 INVALID_ARGUMENT API key not valid")
    try:
        call_with_backoff(bad_key, sleep=slept.append)
        ok2 = False
    except RuntimeError:
        ok2 = True
    def always503():
        raise RuntimeError("503 UNAVAILABLE")
    try:
        call_with_backoff(always503, max_retries=2, base_delay=1.0, sleep=lambda s: None)
        ok3 = False
    except RuntimeError:
        ok3 = True
    if ok1 and ok2 and ok3:
        print(f"  -> PASS (503 두 번 후 성공, 대기 {slept[:2]}초 / 키 오류는 즉시 실패 / 계속 503 이면 포기)")
    else:
        print(f"  -> FAIL ok1={ok1} ok2={ok2} ok3={ok3} slept={slept}")
        failures.append("backoff")

    # --- 12. 429: 서버 대기 시간 존중, 하루 한도는 즉시 포기 ------------------
    print("\n[12] 429 분당 한도는 서버가 말한 만큼 대기, 하루 한도는 즉시 포기")
    seq = {"n": 0}
    def per_minute():
        seq["n"] += 1
        if seq["n"] == 1:
            raise RuntimeError("ClientError: 429 RESOURCE_EXHAUSTED quotaId "
                               "GenerateRequestsPerMinutePerProjectPerModel-FreeTier "
                               "'retryDelay': '23s'")
        return "ok"
    waits = []
    out, n, w = call_with_backoff(per_minute, base_delay=2.0, sleep=waits.append)
    ok1 = out == "ok" and waits == [24.0]
    def per_day():
        raise RuntimeError("ClientError: 429 RESOURCE_EXHAUSTED quotaId "
                           "GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    waits2 = []
    try:
        call_with_backoff(per_day, sleep=waits2.append); ok2 = False
    except RuntimeError as e:
        ok2 = waits2 == [] and getattr(e, "server_retries", None) == 0
    if ok1 and ok2:
        print("  -> PASS (분당: 24초 대기 후 성공 / 하루: 기다리지 않고 바로 실패)")
    else:
        print(f"  -> FAIL ok1={ok1} waits={waits} ok2={ok2} waits2={waits2}")
        failures.append("quota")

    # --- 13. 수행 보류 (unsupported) --------------------------------------
    print("\n[13] 수행 보류: 없는 위치·없는 물체는 unsupported, 지어낸 id 는 검증기로")
    import commands as cmdlib
    import scene as scene_mod
    from validator import Validator
    ok = True
    raw = '{"type":"unsupported","reason":"현재 장면 정보에 창가 위치가 정의되어 있지 않습니다.","object_id":"","axis":"x","amount_m":0}'
    got = cmdlib.validate_structure(extract_json(raw))
    ok &= got == {"type": "unsupported",
                  "reason": "현재 장면 정보에 창가 위치가 정의되어 있지 않습니다."}
    pm = Parser(MockBackend())
    r1 = pm.parse("의자를 창가로 옮겨줘", _FAKE_SCENE)
    ok &= r1.ok and r1.command["type"] == "unsupported"
    r2 = pm.parse("책상을 창가로 옮겨줘", _FAKE_SCENE)       # 없는 물체도 보류
    ok &= r2.ok and r2.command["type"] == "unsupported"
    r3 = pm.parse("desk_01 을 오른쪽으로", _FAKE_SCENE)      # 지어낸 id 는 검증기가 막는다
    ok &= r3.ok and r3.command.get("object_id") == "desk_01"
    sc = scene_mod._fake_scene()
    before = [dict(o, position=list(o["position"])) for o in sc.objects]
    res = Validator(sc.room).check(sc, r1.command)
    entry = sc.apply(r1.command)
    ok &= res.allowed and not res.issues and entry.get("deferred") is True
    ok &= [o["position"] for o in sc.objects] == [o["position"] for o in before]
    ok &= "unsupported" in SYSTEM_PROMPT and "정의되어 있지 않습니다" in SYSTEM_PROMPT
    if ok:
        print(f"  -> PASS ({entry['message']})")
        print("     장면 불변, 검증기는 판단하지 않음(통과), 지어낸 id(desk_01)는 검증기 방어선으로")
    else:
        print(f"  -> FAIL r1={r1} r2={r2} res={res} entry={entry}")
        failures.append("unsupported")

    # --- 14. 색 바꾸기 -----------------------------------------------------
    print("\n[14] 색: set_color / reset_color, 장면 설명에 색 표시")
    import scene as scene_mod2
    ok = True
    pm2 = Parser(MockBackend())
    r1 = pm2.parse("의자를 빨갛게 바꿔줘", _FAKE_SCENE)
    ok &= r1.ok and r1.command == {"type": "set_color", "object_id": "chair_01",
                                   "rgb": [220, 40, 40]}
    r2 = pm2.parse("의자 색을 원래대로 해줘", _FAKE_SCENE)
    ok &= r2.ok and r2.command == {"type": "reset_color", "object_id": "chair_01"}
    raw = '{"type":"set_color","object_id":"plant_01","rgb":[40,80,220],"axis":"x","degrees":0}'
    ok &= extract_json(raw) == {"type": "set_color", "object_id": "plant_01", "rgb": [40, 80, 220]}
    sc2 = scene_mod2._fake_scene()
    sc2.apply(r1.command)
    desc = sc2.describe_for_llm()
    ok &= "색 RGB(220, 40, 40)" in desc
    sc2.undo()
    ok &= sc2.get("chair_01").get("color") is None
    r3 = pm2.parse("의자 다리만 빨갛게 바꿔줘", _FAKE_SCENE)
    ok &= r3.ok and r3.command["type"] == "unsupported"
    ok &= "set_color" in SYSTEM_PROMPT and "reset_color" in SYSTEM_PROMPT and "다리만" in SYSTEM_PROMPT
    if ok:
        print("  -> PASS (빨갛게 -> RGB(220,40,40), 원래 색 -> reset_color, 되돌리기로 색 복원)")
    else:
        print(f"  -> FAIL r1={r1} r2={r2}")
        failures.append("color")

    # --- 15. 위에 올리기 ---------------------------------------------------
    print("\n[15] 위에 올리기: y = 아래 물체 윗면 높이")
    scene_txt = _FAKE_SCENE + "\n- table_01 (탁자): 위치 (0.00, -1.00), 회전 0도, 크기 0.82x0.50x0.41m"
    r = Parser(MockBackend()).parse("화분을 탁자 위에 올려줘", scene_txt)
    ok = r.ok and r.command == {"type": "move_to", "object_id": "plant_01",
                                "position": [0.0, 0.5, -1.0]}
    ok &= "윗면 높이" in SYSTEM_PROMPT and "가로(x) x 높이(y) x 깊이(z)" in SYSTEM_PROMPT
    if ok:
        print(f"  -> PASS ({r.command})")
    else:
        print(f"  -> FAIL {r}")
        failures.append("on_top")

    print("\n" + "=" * 62)
    if failures:
        print(f"FAIL: {len(failures)}개 — {failures}")
        return False
    print("ALL PASS — parser.py 정상")
    print("=" * 62)
    return True


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        raise SystemExit(0 if selftest() else 1)
    print(__doc__)
    print("사용법:  python parser.py selftest")
