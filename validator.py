"""
validator.py — 실행 전 공간·의미 검증.

메타버스컴퓨팅 기말 프로젝트 / 3단계 — 이 프로젝트의 기여점

무엇을 하는가
-------------
LLM 이 만든 명령을 **실행하기 전에** 시뮬레이션해서, 그 결과가 말이 되는지
본다. 안 되면 거부하고 이유를 남긴다.

commands.py 와의 분담
---------------------
    commands.py   구조·자료형        "amount_m 자리에 숫자가 왔나"
    validator.py  공간·의미          "그렇게 옮기면 벽을 뚫나"

비교 실험에서 **기본 방식도 commands.py 검사는 통과**시킨다. 그래야 공간
검증의 효과만 분리된다.

거부를 두 종류로 나눈다 (실험 정직성의 핵심)
--------------------------------------------
검증기가 막은 명령이라고 전부 "검증기의 성과"가 아니다. 없는 객체 id 는
기본 방식도 어차피 실행하다 터진다. 그걸 성과로 세면 결과가 부풀려진다.

그래서 모든 거부에 baseline_outcome 을 붙인다:

    "error"         기본 방식도 실행 중 실패했을 것 — 검증기는 더 일찍,
                    더 친절하게 알려줄 뿐 결과는 같다
    "silent_wrong"  기본 방식은 **조용히 잘못 실행**했을 것 — 벽을 뚫은
                    장면이 그대로 남는다. 여기가 검증기의 진짜 기여

실험 보고 시 둘을 따로 집계한다.

검사 항목
---------
    1. 객체 존재          UNKNOWN_OBJECT    (error)
    2. 삭제된 객체 조작    OBJECT_REMOVED    (error)
    3. 바닥 아래로 내려감  BELOW_FLOOR       (silent_wrong)
    4. 방 경계 이탈        OUT_OF_ROOM       (silent_wrong)
    5. 객체 간 관통        COLLISION         (silent_wrong)
    6. 공중에 뜸           FLOATING          (silent_wrong)  — 11/18 추가
       바닥이나 다른 물체 윗면 위에 있지 않은 물체. 명령 대상만이 아니라
       이번 명령 때문에 받침을 잃은 물체(예: 탁자를 치워서 뜬 화분)도 잡는다.

사용법
------
    python validator.py selftest

    from validator import Validator
    v = Validator(scene.room)
    result = v.check(scene, command)
    if result.allowed:
        scene.apply(command)
    else:
        print(result.reason())
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

import commands as cmdlib
from commands import CommandError

# 접촉 허용 오차. 의자 다리가 러그에 1cm 걸치는 걸 관통이라 부르면
# 멀쩡한 명령을 막게 된다 (= 오거부율 상승).
DEFAULT_TOLERANCE_M = 0.05
SUPPORT_TOL_M = 0.03       # 물체 바닥이 받침 윗면에서 이만큼 안에 있으면 '놓였다'

BASELINE_ERROR = "error"
BASELINE_SILENT = "silent_wrong"


@dataclass
class Issue:
    code: str
    message: str
    baseline_outcome: str      # BASELINE_ERROR | BASELINE_SILENT
    detail: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


@dataclass
class Result:
    allowed: bool
    issues: list[Issue]
    simulated: list[dict] | None = None

    def reason(self) -> str:
        if self.allowed:
            return "통과"
        return " / ".join(str(i) for i in self.issues)

    @property
    def codes(self) -> list[str]:
        return [i.code for i in self.issues]

    def only_baseline_errors(self) -> bool:
        """거부 사유가 전부 '기본 방식도 어차피 실패' 라면 True.

        실험에서 이 경우는 검증기의 고유 성과로 세지 않는다.
        """
        return bool(self.issues) and all(
            i.baseline_outcome == BASELINE_ERROR for i in self.issues
        )


# ---------------------------------------------------------------------------
def _aabb(obj: dict) -> tuple[np.ndarray, np.ndarray]:
    """상태 dict 하나의 축정렬 경계상자. scene.Scene.aabb 와 같은 규칙.

    회전이 90도 배수면 가로/깊이를 맞바꾸고, 그 외에는 대각선으로 감싼다.
    과소평가하면 관통을 놓치므로 보수적으로 잡는다.
    """
    s = obj.get("scale", 1.0)
    w, h, d = (v * s for v in obj["dims_m"])
    deg = obj.get("rotation_y", 0.0) % 360.0
    if abs(deg % 90.0) < 1e-6:
        if abs(deg % 180.0 - 90.0) < 1e-6:
            w, d = d, w
    else:
        diag = float(np.hypot(w, d))
        w = d = diag
    cx, cy, cz = obj["position"]
    return (np.array([cx - w / 2, cy, cz - d / 2]),
            np.array([cx + w / 2, cy + h, cz + d / 2]))


def _penetration(a: dict, b: dict) -> tuple[float, np.ndarray]:
    """두 객체의 관통 깊이와 축별 겹침량.

    AABB 가 겹치려면 세 축 모두 겹쳐야 한다. 관통 깊이는 축별 겹침 중
    **최솟값** — 그만큼만 밀면 떨어진다는 뜻이다. 살짝 스친 경우 이 값이
    작게 나오므로 허용 오차로 걸러낼 수 있다.
    """
    lo_a, hi_a = _aabb(a)
    lo_b, hi_b = _aabb(b)
    overlap = np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b)
    if np.any(overlap <= 0):
        return 0.0, overlap
    return float(overlap.min()), overlap



def _supported(obj: dict, others: list[dict]) -> bool:
    """obj 의 바닥이 방 바닥 또는 다른 보이는 물체의 윗면 위에 놓였는가.

    다른 물체 위로 인정하려면 (1) 바닥 높이가 그 물체 윗면과 SUPPORT_TOL_M 안이고
    (2) obj 의 중심(x, z)이 그 물체 윗면 범위 안이어야 한다.
    """
    lo, _ = _aabb(obj)
    y = float(lo[1])
    if abs(y) <= SUPPORT_TOL_M:
        return True
    cx, cz = obj["position"][0], obj["position"][2]
    for o in others:
        if o["id"] == obj["id"] or not o.get("visible", True):
            continue
        olo, ohi = _aabb(o)
        if (abs(y - float(ohi[1])) <= SUPPORT_TOL_M
                and olo[0] <= cx <= ohi[0] and olo[2] <= cz <= ohi[2]):
            return True
    return False


def _floating_issues(before: list[dict], after: list[dict], target_id: str) -> list["Issue"]:
    """명령 뒤 공중에 뜬 물체. 명령 대상이거나, 명령 전에는 받쳐져 있던 물체만 잡는다
    (원래부터 떠 있던 물체 때문에 모든 명령이 거부되지 않게)."""
    vis_b = [o for o in before if o.get("visible", True)]
    vis_a = [o for o in after if o.get("visible", True)]
    was_ok = {o["id"]: _supported(o, vis_b) for o in vis_b}
    issues = []
    for o in vis_a:
        if _supported(o, vis_a):
            continue
        y = float(_aabb(o)[0][1])
        if y < -1e-6:
            continue                                  # 바닥 아래는 BELOW_FLOOR 가 잡는다
        if o["id"] == target_id:
            msg = (f"'{o['id']}' 가 공중에 뜬다 (바닥 높이 {y:.2f}m 에 받쳐 줄 바닥이나 "
                   f"물체 윗면이 없다)")
        elif was_ok.get(o["id"], False):
            msg = f"'{o['id']}' 가 받침을 잃고 공중에 뜬다 ('{target_id}' 를 바꾼 결과)"
        else:
            continue
        issues.append(Issue("FLOATING", msg, BASELINE_SILENT,
                            {"object": o["id"], "y_bottom": round(y, 3)}))
    return issues


class Validator:
    """실행 전 검증기.

    tolerance_m        이만큼 이하의 관통은 '접촉'으로 보고 허용
    allow_overlap      겹침을 허용할 객체 id 쌍 (예: 의자를 책상 아래로)
    enforce_floor      바닥 아래로 내려가는 것을 막을지
    """

    def __init__(self, room: dict, tolerance_m: float = DEFAULT_TOLERANCE_M,
                 allow_overlap: tuple = (), enforce_floor: bool = True):
        self.room = room
        self.tolerance_m = float(tolerance_m)
        self.allow_overlap = {frozenset(p) for p in allow_overlap}
        self.enforce_floor = enforce_floor

    # -- 시뮬레이션 ---------------------------------------------------------
    def simulate(self, objects: list[dict], command: dict) -> tuple[list[dict], dict]:
        """명령을 적용한 **가상의** 상태 목록을 만든다. 원본은 안 건드린다."""
        cmd = cmdlib.validate_structure(command)
        sim = copy.deepcopy(objects)
        target = None
        for i, o in enumerate(sim):
            if o["id"] == cmd["object_id"]:
                target = i
                break
        if target is None:
            return sim, cmd
        sim[target] = cmdlib.apply_to_state(sim[target], cmd)
        return sim, cmd

    # -- 검증 ---------------------------------------------------------------
    def check(self, scene, command: dict) -> Result:
        """명령을 검사한다. scene 은 읽기만 한다."""
        issues: list[Issue] = []

        # 구조 검사는 기본 방식도 하므로 여기서 실패하면 그대로 올린다
        cmd = cmdlib.validate_structure(command)

        # 수행 보류는 검증기가 판단할 대상이 아니다. 통과시키면 scene.apply 가
        # 아무것도 바꾸지 않으므로 기본·제안 방식이 똑같이 처리된다.
        # 실험 집계에서는 명령 종류(cmdlib.is_deferral)로 따로 센다.
        if cmdlib.is_deferral(cmd):
            return Result(True, [])

        objects = scene.objects
        target = next((o for o in objects if o["id"] == cmd["object_id"]), None)

        # --- 1. 객체 존재 ---------------------------------------------------
        if target is None:
            known = ", ".join(o["id"] for o in objects) or "(없음)"
            return Result(False, [Issue(
                "UNKNOWN_OBJECT",
                f"'{cmd['object_id']}' 는 장면에 없다. 있는 객체: {known}",
                BASELINE_ERROR,
                {"requested": cmd["object_id"],
                 "available": [o["id"] for o in objects]},
            )])

        # --- 2. 삭제된 객체 -------------------------------------------------
        if not target["visible"] and cmd["type"] != "reset":
            return Result(False, [Issue(
                "OBJECT_REMOVED",
                f"'{cmd['object_id']}' 는 삭제된 상태다. reset 으로 되살릴 수 있다",
                BASELINE_ERROR,
                {"object_id": cmd["object_id"]},
            )])

        sim, _ = self.simulate(objects, command)
        moved = next(o for o in sim if o["id"] == cmd["object_id"])

        # remove: 자리를 차지하는 검사는 의미 없지만, 그 위에 있던 물체가 뜰 수 있다
        if cmd["type"] == "remove":
            issues = (_floating_issues(objects, sim, moved["id"])
                      if self.enforce_floor else [])
            return Result(not issues, issues, sim)

        lo, hi = _aabb(moved)

        # --- 3. 바닥 아래 ---------------------------------------------------
        if self.enforce_floor and lo[1] < -1e-6:
            issues.append(Issue(
                "BELOW_FLOOR",
                f"'{moved['id']}' 가 바닥 아래로 {-lo[1]:.2f}m 내려간다",
                BASELINE_SILENT,
                {"y_min": float(lo[1])},
            ))

        # --- 4. 방 경계 -----------------------------------------------------
        hw, hd = self.room["width"] / 2.0, self.room["depth"] / 2.0
        over = {}
        if lo[0] < -hw:
            over["x_min"] = round(float(-hw - lo[0]), 3)
        if hi[0] > hw:
            over["x_max"] = round(float(hi[0] - hw), 3)
        if lo[2] < -hd:
            over["z_min"] = round(float(-hd - lo[2]), 3)
        if hi[2] > hd:
            over["z_max"] = round(float(hi[2] - hd), 3)
        if "height" in self.room and hi[1] > self.room["height"]:
            over["y_max"] = round(float(hi[1] - self.room["height"]), 3)

        if over:
            worst = max(over.values())
            issues.append(Issue(
                "OUT_OF_ROOM",
                f"'{moved['id']}' 가 방 밖으로 최대 {worst:.2f}m 벗어난다",
                BASELINE_SILENT,
                {"overshoot_m": over,
                 "room": [self.room["width"], self.room["depth"]]},
            ))

        # --- 5. 객체 간 관통 -------------------------------------------------
        for other in sim:
            if other["id"] == moved["id"] or not other["visible"]:
                continue
            if frozenset((moved["id"], other["id"])) in self.allow_overlap:
                continue
            depth, overlap = _penetration(moved, other)
            if depth > self.tolerance_m:
                issues.append(Issue(
                    "COLLISION",
                    f"'{moved['id']}' 가 '{other['id']}' 를 {depth:.2f}m 관통한다",
                    BASELINE_SILENT,
                    {"other": other["id"],
                     "penetration_m": round(depth, 4),
                     "overlap_xyz": [round(float(v), 4) for v in overlap]},
                ))

        # --- 6. 공중에 뜸 ---------------------------------------------------
        if self.enforce_floor:
            issues.extend(_floating_issues(objects, sim, moved["id"]))

        return Result(not issues, issues, sim)

    # -- 편의 ---------------------------------------------------------------
    def apply_checked(self, scene, command: dict) -> dict:
        """검증을 통과하면 적용하고, 아니면 적용하지 않는다.

        반환: {"applied", "result", "entry"}
        """
        res = self.check(scene, command)
        if not res.allowed:
            return {"applied": False, "result": res, "entry": None}
        entry = scene.apply(command)
        return {"applied": True, "result": res, "entry": entry}


# ---------------------------------------------------------------------------
def selftest() -> bool:
    from scene import _fake_scene

    print("=" * 62)
    print("validator selftest (GPU 불필요)")
    print("=" * 62)
    failures = []

    def fresh():
        sc = _fake_scene()
        return sc, Validator(sc.room)

    # 가짜 장면: 의자 (-0.7, 0) 0.53x0.90x0.55 / 화분 (0.7, 0.3) 0.28x0.40x0.27
    # 방 4.0 x 5.0  ->  x 는 ±2.0, z 는 ±2.5

    # --- 1. 정상 명령은 통과 ----------------------------------------------
    print("\n[1] 정상 명령은 통과해야 한다 (오거부율이 여기 달렸다)")
    sc, v = fresh()
    good = [
        {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5},
        {"type": "rotate", "object_id": "chair_01", "degrees": 90},
        {"type": "move_to", "object_id": "plant_01", "position": [-1.5, 0.0, 1.8]},
        {"type": "scale", "object_id": "plant_01", "factor": 1.5},
        {"type": "remove", "object_id": "plant_01"},
    ]
    for c in good:
        r = v.check(sc, c)
        mark = "ok" if r.allowed else f"FAIL — {r.reason()}"
        print(f"  [{mark}] {cmdlib.describe(c)}")
        if not r.allowed:
            failures.append("false_reject")

    # --- 2. 방 밖으로 나가면 거부 ------------------------------------------
    print("\n[2] 방 경계 이탈")
    sc, v = fresh()
    r = v.check(sc, {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 5.0})
    print(f"  {r.reason()}")
    print(f"  상세: {r.issues[0].detail['overshoot_m'] if r.issues else '-'}")
    if not r.allowed and "OUT_OF_ROOM" in r.codes:
        print("  -> PASS")
    else:
        failures.append("out_of_room")

    # --- 3. 바닥 아래 ------------------------------------------------------
    print("\n[3] 바닥 아래로 내려감")
    sc, v = fresh()
    r = v.check(sc, {"type": "translate", "object_id": "chair_01", "axis": "y", "amount_m": -0.5})
    print(f"  {r.reason()}")
    if not r.allowed and "BELOW_FLOOR" in r.codes:
        print("  -> PASS")
    else:
        failures.append("below_floor")

    # --- 4. 관통 ------------------------------------------------------------
    print("\n[4] 다른 객체 관통")
    sc, v = fresh()
    # 화분을 의자 자리로 정확히 겹쳐 보낸다
    r = v.check(sc, {"type": "move_to", "object_id": "plant_01", "position": [-0.7, 0.0, 0.0]})
    print(f"  {r.reason()}")
    if r.issues:
        print(f"  관통 깊이 {r.issues[0].detail['penetration_m']} m")
    if not r.allowed and "COLLISION" in r.codes:
        print("  -> PASS")
    else:
        failures.append("collision")

    # --- 5. 살짝 스치는 건 허용 ---------------------------------------------
    print("\n[5] 허용 오차 이내의 접촉은 통과 (과잉 거부 방지)")
    sc, v = fresh()
    # 의자 오른쪽 끝 x=-0.435, 화분 왼쪽 끝은 x-0.14.
    # 화분을 x=-0.325 에 두면 왼쪽 끝 -0.465 -> 3.0cm 겹침 (허용 5cm 이내)
    r = v.check(sc, {"type": "move_to", "object_id": "plant_01", "position": [-0.325, 0.0, 0.0]})
    depth, _ = _penetration(
        next(o for o in v.simulate(sc.objects, {"type": "move_to", "object_id": "plant_01",
                                                "position": [-0.325, 0.0, 0.0]})[0]
             if o["id"] == "plant_01"),
        sc.get("chair_01"))
    print(f"  관통 깊이 {depth*100:.1f} cm / 허용 {v.tolerance_m*100:.0f} cm")
    print(f"  {r.reason()}")
    if r.allowed:
        print("  -> PASS")
    else:
        failures.append("tolerance")

    # --- 6. 예외 쌍은 겹쳐도 허용 -------------------------------------------
    print("\n[6] 예외 쌍 (의자를 책상 아래로 밀어넣는 경우)")
    sc = _fake_scene()
    v2 = Validator(sc.room, allow_overlap=[("chair_01", "plant_01")])
    r = v2.check(sc, {"type": "move_to", "object_id": "plant_01", "position": [-0.7, 0.0, 0.0]})
    print(f"  예외 등록 후: {r.reason()}")
    if r.allowed:
        print("  -> PASS")
    else:
        failures.append("exception_pair")

    # --- 7. 거부 종류 구분 ---------------------------------------------------
    print("\n[7] 거부 종류 구분 (실험 정직성의 핵심)")
    sc, v = fresh()
    cases = [
        ({"type": "rotate", "object_id": "desk_01", "degrees": 90}, BASELINE_ERROR),
        ({"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 9.0}, BASELINE_SILENT),
    ]
    for c, want in cases:
        r = v.check(sc, c)
        got = r.issues[0].baseline_outcome
        mark = "ok" if got == want else f"FAIL (기대 {want})"
        label = "기본 방식도 실패" if got == BASELINE_ERROR else "기본 방식은 조용히 잘못 실행"
        print(f"  [{mark}] {r.codes[0]:16s} -> {label}")
        if got != want:
            failures.append("baseline_outcome")
    sc, v = fresh()
    r1 = v.check(sc, {"type": "rotate", "object_id": "desk_01", "degrees": 90})
    r2 = v.check(sc, {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 9.0})
    print(f"  only_baseline_errors: 없는객체={r1.only_baseline_errors()} / 방이탈={r2.only_baseline_errors()}")
    if not (r1.only_baseline_errors() and not r2.only_baseline_errors()):
        failures.append("only_baseline_errors")

    # --- 8. 거부되면 장면이 바뀌지 않는다 ------------------------------------
    print("\n[8] 거부된 명령은 장면을 바꾸지 않는다")
    sc, v = fresh()
    before = copy.deepcopy(sc.objects)
    out = v.apply_checked(sc, {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 9.0})
    same = sc.objects == before
    print(f"  적용됨={out['applied']} / 장면 동일={same}")
    if not out["applied"] and same:
        print("  -> PASS")
    else:
        failures.append("no_mutation")

    # --- 9. 통과한 명령은 실제로 적용된다 -------------------------------------
    print("\n[9] 통과한 명령은 적용된다")
    sc, v = fresh()
    out = v.apply_checked(sc, {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5})
    pos = sc.get("chair_01")["position"]
    print(f"  적용됨={out['applied']} / 위치 {pos}")
    if out["applied"] and pos == [-0.2, 0.0, 0.0]:
        print("  -> PASS")
    else:
        failures.append("apply_checked")

    # --- 공중에 뜸 / 위에 올리기 ---------------------------------------------
    print("\n[뜸] 탁자 위에 올리기는 통과, 공중에 뜨면 FLOATING")
    import copy as _copy
    def with_table():
        sc = _fake_scene()
        t = _copy.deepcopy(sc.objects[0])
        t.update(id="table_01", name="탁자", dims_m=[0.82, 0.50, 0.41], height_m=0.5,
                 position=[0.0, 0.0, -1.0])
        t["initial"] = {"position": [0.0, 0.0, -1.0], "rotation_y": 0.0, "scale": 1.0}
        sc.objects.append(t)
        return sc
    v = Validator({"width": 4.0, "depth": 5.0, "height": 2.6})
    on_top = {"type": "move_to", "object_id": "plant_01", "position": [0.0, 0.5, -1.0]}
    cases = [
        ("탁자 위 (y=0.5, 윗면 안)", on_top, True, None),
        ("애매한 높이 (y=0.3)", {"type": "move_to", "object_id": "plant_01",
                                 "position": [0.0, 0.3, -1.0]}, False, "FLOATING"),
        ("허공 (탁자 밖, y=0.5)", {"type": "move_to", "object_id": "plant_01",
                                   "position": [1.5, 0.5, 1.0]}, False, "FLOATING"),
    ]
    ok = True
    for label, cmd, want_ok, want_code in cases:
        sc = with_table()
        r = v.check(sc, cmd)
        good = r.allowed == want_ok and (want_code is None or want_code in r.codes)
        ok &= good
        print(f"  {label:26s} -> {r.reason()[:60]}  {'PASS' if good else 'FAIL'}")
    # 화분을 올려둔 뒤 탁자를 옮기거나 지우면 화분이 뜬다
    for label, cmd in (("탁자 이동 (화분이 올라가 있음)",
                        {"type": "translate", "object_id": "table_01", "axis": "x", "amount_m": 1.0}),
                       ("탁자 삭제 (화분이 올라가 있음)",
                        {"type": "remove", "object_id": "table_01"})):
        sc = with_table(); sc.apply(on_top)
        r = v.check(sc, cmd)
        good = (not r.allowed) and "FLOATING" in r.codes and "plant_01" in r.reason()
        ok &= good
        print(f"  {label:26s} -> {r.reason()[:60]}  {'PASS' if good else 'FAIL'}")
    sc = with_table(); sc.apply(on_top)
    r = v.check(sc, {"type": "move_to", "object_id": "plant_01", "position": [1.0, 0.0, 1.0]})
    good = r.allowed
    ok &= good
    print(f"  {'탁자 위에서 바닥으로 내림':26s} -> {r.reason()[:60]}  {'PASS' if good else 'FAIL'}")
    if not ok:
        failures.append("floating")

    print("\n" + "=" * 62)
    print(f"FAIL — {sorted(set(failures))}" if failures else "ALL PASS")
    print("=" * 62)
    return not failures


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
