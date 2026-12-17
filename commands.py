"""
commands.py — 조작 명령의 형식 검사와 상태 전이.

메타버스컴퓨팅 기말 프로젝트 / 2단계

역할 분담 (실험 설계상 중요)
---------------------------
이 파일은 **구조·자료형 검사**만 한다. 명령이 알려진 종류인지, 필수 항목이
있는지, 숫자 자리에 숫자가 들어왔는지.

**공간·의미 검증**(방을 벗어나는가, 다른 물체를 관통하는가, 그 객체가
실제로 존재하는가)은 3단계 validator.py 가 맡는다.

비교 실험에서 기본 방식과 제안 방식 **둘 다** 이 파일의 검사는 통과시킨다.
그래야 "검증의 효과"만 분리해서 측정할 수 있다. 구조 검사까지 제안 방식에만
두면 기본 방식이 깨진 JSON에 그냥 죽어버려서 비교가 무의미해진다.

명령 형식
---------
    {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5}
    {"type": "move_to",   "object_id": "chair_01", "position": [1.2, 0.0, -0.3]}
    {"type": "rotate",    "object_id": "chair_01", "degrees": 90}
    {"type": "scale",     "object_id": "chair_01", "factor": 1.1}
    {"type": "remove",    "object_id": "chair_01"}
    {"type": "reset",     "object_id": "chair_01"}

단위 규약
---------
    이동 = 미터 / 회전 = 도(y축) / 크기 = 배율
    +X 오른쪽, +Y 위, +Z 앞(보는 사람 쪽)
"""

from __future__ import annotations

import copy

COMMAND_TYPES = ("translate", "move_to", "rotate", "scale", "remove", "reset",
                 "set_color", "reset_color", "unsupported")
# 수행 보류: 장면 정보만으로 수행할 수 없다고 LLM 이 답한 경우.
# 기본·제안 방식 모두 장면을 바꾸지 않고 이유만 보인다. 검증기 성과로 세지 않는다.
DEFERRAL_TYPES = ("unsupported",)


def is_deferral(command) -> bool:
    return isinstance(command, dict) and command.get("type") in DEFERRAL_TYPES
AXES = ("x", "y", "z")

# 회전은 y축만. 가구는 바닥에 놓이므로 자유도를 줄이면 LLM 성공률이 오른다.
# 크기 배율의 상한/하한은 "5000배" 같은 터무니없는 값을 구조 단계에서 거르려는 것이지
# 공간적 타당성 판단이 아니다. 그건 validator 몫.
SCALE_MIN, SCALE_MAX = 0.1, 10.0
TRANSLATE_LIMIT_M = 100.0


class CommandError(Exception):
    """명령을 적용할 수 없을 때. code 로 실험에서 오류 종류를 집계한다."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


# ---------------------------------------------------------------------------
# 구조 검사
# ---------------------------------------------------------------------------
def _need(command: dict, key: str):
    if key not in command:
        raise CommandError("MISSING_FIELD", f"'{key}' 항목이 없다")
    return command[key]


def _number(value, key: str) -> float:
    # bool 은 int 의 하위형이라 따로 막는다. True 가 1.0 으로 통과하면 안 된다.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CommandError("BAD_TYPE", f"'{key}' 는 숫자여야 한다 (받은 값: {value!r})")
    v = float(value)
    if v != v or v in (float("inf"), float("-inf")):
        raise CommandError("BAD_TYPE", f"'{key}' 가 유한한 숫자가 아니다")
    return v


def validate_structure(command) -> dict:
    """명령의 구조와 자료형만 검사. 통과하면 정규화된 dict 를 돌려준다.

    공간적 타당성은 보지 않는다 (그건 validator.py).
    """
    if not isinstance(command, dict):
        raise CommandError("NOT_A_DICT", f"명령은 객체여야 한다 (받은 형: {type(command).__name__})")

    ctype = _need(command, "type")
    if not isinstance(ctype, str) or ctype not in COMMAND_TYPES:
        raise CommandError(
            "UNKNOWN_TYPE",
            f"알 수 없는 조작 '{ctype}' (가능: {', '.join(COMMAND_TYPES)})",
        )

    if ctype == "unsupported":
        reason = _need(command, "reason")
        if not isinstance(reason, str) or not reason.strip():
            raise CommandError("BAD_TYPE", "'reason' 은 비어 있지 않은 문자열이어야 한다")
        out = {"type": ctype, "reason": reason.strip()}
        oid = command.get("object_id")
        if isinstance(oid, str) and oid.strip():
            out["object_id"] = oid
        return out

    object_id = _need(command, "object_id")
    if not isinstance(object_id, str) or not object_id.strip():
        raise CommandError("BAD_TYPE", "'object_id' 는 비어 있지 않은 문자열이어야 한다")

    out = {"type": ctype, "object_id": object_id}

    if ctype == "translate":
        axis = _need(command, "axis")
        if axis not in AXES:
            raise CommandError("BAD_AXIS", f"axis 는 x, y, z 중 하나여야 한다 (받은 값: {axis!r})")
        amount = _number(_need(command, "amount_m"), "amount_m")
        if abs(amount) > TRANSLATE_LIMIT_M:
            raise CommandError(
                "OUT_OF_RANGE",
                f"이동 거리 {amount}m 는 구조적으로 허용 범위를 벗어난다 (±{TRANSLATE_LIMIT_M}m)",
            )
        out["axis"], out["amount_m"] = axis, amount

    elif ctype == "move_to":
        pos = _need(command, "position")
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise CommandError("BAD_TYPE", "'position' 은 길이 3 의 배열이어야 한다")
        out["position"] = [_number(v, f"position[{i}]") for i, v in enumerate(pos)]

    elif ctype == "rotate":
        out["degrees"] = _number(_need(command, "degrees"), "degrees")

    elif ctype == "scale":
        factor = _number(_need(command, "factor"), "factor")
        if not (SCALE_MIN <= factor <= SCALE_MAX):
            raise CommandError(
                "OUT_OF_RANGE",
                f"배율 {factor} 는 허용 범위를 벗어난다 ({SCALE_MIN}~{SCALE_MAX})",
            )
        out["factor"] = factor

    elif ctype == "set_color":
        rgb = _need(command, "rgb")
        if not isinstance(rgb, (list, tuple)) or len(rgb) != 3:
            raise CommandError("BAD_TYPE", "'rgb' 는 길이 3 의 배열이어야 한다 (0~255)")
        vals = [_number(v, f"rgb[{i}]") for i, v in enumerate(rgb)]
        if any(v < 0 or v > 255 for v in vals):
            raise CommandError("OUT_OF_RANGE", f"rgb 값은 0~255 여야 한다 (받은 값: {vals})")
        out["rgb"] = [int(round(v)) for v in vals]

    # remove, reset, reset_color 는 추가 항목이 없다
    return out


# ---------------------------------------------------------------------------
# 상태 전이
# ---------------------------------------------------------------------------
def apply_to_state(state: dict, command: dict) -> dict:
    """객체 하나의 상태에 명령을 적용한 **새 상태**를 반환. 원본은 건드리지 않는다.

    state 형식:
        {"id", "name", "position": [x,y,z], "rotation_y": deg,
         "scale": 1.0, "visible": True, "initial": {...}}
    """
    cmd = validate_structure(command)
    ctype = cmd["type"]
    new = copy.deepcopy(state)
    if ctype in DEFERRAL_TYPES:
        return new                     # 보류: 상태 변화 없음

    if ctype == "translate":
        idx = AXES.index(cmd["axis"])
        new["position"][idx] = round(new["position"][idx] + cmd["amount_m"], 6)

    elif ctype == "move_to":
        new["position"] = [round(v, 6) for v in cmd["position"]]

    elif ctype == "rotate":
        # 360 으로 감싸서 각도가 무한정 커지지 않게 한다
        new["rotation_y"] = round((new["rotation_y"] + cmd["degrees"]) % 360.0, 6)

    elif ctype == "scale":
        new["scale"] = round(new["scale"] * cmd["factor"], 6)

    elif ctype == "remove":
        new["visible"] = False

    elif ctype == "set_color":
        new["color"] = list(cmd["rgb"])

    elif ctype == "reset_color":
        new["color"] = None

    elif ctype == "reset":
        init = new.get("initial")
        if not init:
            raise CommandError("NO_INITIAL", f"'{new['id']}' 에 초기 상태 기록이 없다")
        new["position"] = list(init["position"])
        new["rotation_y"] = float(init["rotation_y"])
        new["scale"] = float(init.get("scale", 1.0))
        new["visible"] = True
        new["color"] = init.get("color")

    return new


def describe(command: dict) -> str:
    """사람이 읽을 한 줄 설명. 로그와 데모 영상 자막에 쓴다."""
    c = validate_structure(command)
    if c["type"] == "unsupported":
        return f"수행 보류: {c['reason']}"
    t, oid = c["type"], c["object_id"]
    if t == "translate":
        return f"{oid} 를 {c['axis'].upper()}축으로 {c['amount_m']:+.2f}m 이동"
    if t == "move_to":
        p = c["position"]
        return f"{oid} 를 ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) 로 이동"
    if t == "rotate":
        return f"{oid} 를 y축으로 {c['degrees']:+.0f}도 회전"
    if t == "scale":
        return f"{oid} 크기 x{c['factor']:.2f}"
    if t == "remove":
        return f"{oid} 삭제"
    if t == "set_color":
        r, g, b = c["rgb"]
        return f"{oid} 색을 RGB({r}, {g}, {b}) 로 변경"
    if t == "reset_color":
        return f"{oid} 원래 색으로 복원"
    return f"{oid} 초기 상태로 복원"


# ---------------------------------------------------------------------------
def selftest() -> bool:
    print("=" * 62)
    print("commands selftest")
    print("=" * 62)
    failures = []

    def base_state():
        return {
            "id": "chair_01", "name": "의자",
            "position": [0.0, 0.0, 0.0], "rotation_y": 0.0,
            "scale": 1.0, "visible": True,
            "initial": {"position": [0.0, 0.0, 0.0], "rotation_y": 0.0, "scale": 1.0},
        }

    # --- 1. 정상 명령 -----------------------------------------------------
    print("\n[1] 정상 명령 적용")
    s = base_state()
    s = apply_to_state(s, {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5})
    s = apply_to_state(s, {"type": "rotate", "object_id": "chair_01", "degrees": 90})
    s = apply_to_state(s, {"type": "scale", "object_id": "chair_01", "factor": 2.0})
    print(f"  위치 {s['position']} / 회전 {s['rotation_y']}도 / 배율 {s['scale']}")
    ok = s["position"] == [0.5, 0.0, 0.0] and s["rotation_y"] == 90.0 and s["scale"] == 2.0
    print("  -> PASS" if ok else "  -> FAIL")
    if not ok:
        failures.append("apply")

    # --- 2. 원본 불변 -----------------------------------------------------
    print("\n[2] 원본 상태는 바뀌지 않는다")
    orig = base_state()
    _ = apply_to_state(orig, {"type": "translate", "object_id": "chair_01", "axis": "z", "amount_m": 9.0})
    print(f"  원본 위치 {orig['position']} (기대 [0.0, 0.0, 0.0])")
    if orig["position"] == [0.0, 0.0, 0.0]:
        print("  -> PASS")
    else:
        failures.append("immutable")

    # --- 3. 회전 누적과 360 감싸기 ----------------------------------------
    print("\n[3] 회전 누적")
    s = base_state()
    for _ in range(5):
        s = apply_to_state(s, {"type": "rotate", "object_id": "chair_01", "degrees": 90})
    print(f"  90도 x 5 = {s['rotation_y']}도 (기대 90.0)")
    if s["rotation_y"] == 90.0:
        print("  -> PASS")
    else:
        failures.append("rotate_wrap")

    # --- 4. reset -----------------------------------------------------------
    print("\n[4] reset 으로 초기 상태 복원")
    s = base_state()
    s = apply_to_state(s, {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 3.0})
    s = apply_to_state(s, {"type": "remove", "object_id": "chair_01"})
    s = apply_to_state(s, {"type": "reset", "object_id": "chair_01"})
    print(f"  위치 {s['position']} / 표시 {s['visible']}")
    if s["position"] == [0.0, 0.0, 0.0] and s["visible"]:
        print("  -> PASS")
    else:
        failures.append("reset")

    # --- 5. 잘못된 명령이 올바른 code 로 거부되는가 -------------------------
    print("\n[5] 잘못된 명령 거부 (실험의 '잘못된 명령 실행률'이 여기 달렸다)")
    bad = [
        ({"type": "fly", "object_id": "chair_01"}, "UNKNOWN_TYPE"),
        ({"object_id": "chair_01"}, "MISSING_FIELD"),
        ({"type": "translate", "object_id": "chair_01", "axis": "w", "amount_m": 1}, "BAD_AXIS"),
        ({"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": "조금"}, "BAD_TYPE"),
        ({"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 5000}, "OUT_OF_RANGE"),
        ({"type": "scale", "object_id": "chair_01", "factor": 0.0}, "OUT_OF_RANGE"),
        ({"type": "rotate", "object_id": "", "degrees": 90}, "BAD_TYPE"),
        ("문자열", "NOT_A_DICT"),
        ({"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": True}, "BAD_TYPE"),
    ]
    for cmd, want in bad:
        try:
            apply_to_state(base_state(), cmd)
            print(f"  FAIL: {cmd} 가 통과해버렸다")
            failures.append("should_reject")
        except CommandError as e:
            mark = "ok" if e.code == want else f"FAIL (기대 {want})"
            print(f"  [{mark}] {e.code:14s} {e.message[:44]}")
            if e.code != want:
                failures.append(f"code_{want}")

    # --- 6. describe --------------------------------------------------------
    print("\n[6] 사람이 읽을 설명")
    for c in (
        {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5},
        {"type": "rotate", "object_id": "plant_01", "degrees": -90},
        {"type": "remove", "object_id": "chair_01"},
    ):
        print(f"  {describe(c)}")

    # --- 7. 수행 보류 ------------------------------------------------------
    print("\n[7] unsupported: reason 필수, object_id 선택, 상태 불변")
    ok = True
    c1 = validate_structure({"type": "unsupported",
                             "reason": "현재 장면 정보에 창가 위치가 정의되어 있지 않습니다."})
    ok &= c1 == {"type": "unsupported",
                 "reason": "현재 장면 정보에 창가 위치가 정의되어 있지 않습니다."}
    ok &= is_deferral(c1) and not is_deferral({"type": "remove", "object_id": "a"})
    for bad in ({"type": "unsupported"}, {"type": "unsupported", "reason": "  "}):
        try:
            validate_structure(bad); ok = False
        except CommandError:
            pass
    st = {"id": "chair_01", "name": "의자", "position": [0.0, 0.0, 0.0],
          "rotation_y": 0.0, "scale": 1.0, "visible": True,
          "initial": {"position": [0.0, 0.0, 0.0], "rotation_y": 0.0, "scale": 1.0}}
    ok &= apply_to_state(st, c1) == st
    ok &= describe(c1).startswith("수행 보류:")
    print(f"  {describe(c1)}")
    print("  -> PASS" if ok else "  -> FAIL")
    if not ok:
        failures.append("unsupported")

    # --- 8. 색 -------------------------------------------------------------
    print("\n[8] set_color / reset_color / reset 이 색도 복원")
    ok = True
    st = {"id": "chair_01", "name": "의자", "position": [0.0, 0.0, 0.0],
          "rotation_y": 0.0, "scale": 1.0, "visible": True,
          "initial": {"position": [0.0, 0.0, 0.0], "rotation_y": 0.0, "scale": 1.0}}
    s1 = apply_to_state(st, {"type": "set_color", "object_id": "chair_01",
                             "rgb": [220, 40.4, 39.6]})
    ok &= s1["color"] == [220, 40, 40] and st.get("color") is None
    moved = apply_to_state(s1, {"type": "translate", "object_id": "chair_01",
                                "axis": "x", "amount_m": 0.5})
    moved = apply_to_state(moved, {"type": "rotate", "object_id": "chair_01", "degrees": 45})
    moved = apply_to_state(moved, {"type": "scale", "object_id": "chair_01", "factor": 1.5})
    rc = apply_to_state(moved, {"type": "reset_color", "object_id": "chair_01"})
    ok &= (rc["color"] is None and rc["position"] == moved["position"]
           and rc["rotation_y"] == moved["rotation_y"] and rc["scale"] == moved["scale"])
    ok &= apply_to_state(s1, {"type": "reset", "object_id": "chair_01"})["color"] is None
    for bad, want in (({"type": "set_color", "object_id": "a", "rgb": [1, 2]}, "BAD_TYPE"),
                      ({"type": "set_color", "object_id": "a", "rgb": [0, 0, 300]}, "OUT_OF_RANGE"),
                      ({"type": "set_color", "object_id": "a"}, "MISSING_FIELD")):
        try:
            validate_structure(bad); ok = False
        except CommandError as e:
            ok &= e.code == want
    print(f"  {describe({'type': 'set_color', 'object_id': 'chair_01', 'rgb': [220, 40, 40]})}")
    print("  -> PASS" if ok else "  -> FAIL")
    if not ok:
        failures.append("color")

    print("\n" + "=" * 62)
    print(f"FAIL — {sorted(set(failures))}" if failures else "ALL PASS")
    print("=" * 62)
    return not failures


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
