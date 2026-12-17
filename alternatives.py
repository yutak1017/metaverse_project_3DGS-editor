"""alternatives.py — 거부 후 대안 위치 제시 (기존 검증기·평가와 별도 기능).

범위 (의도적으로 좁게)
    - 이동 명령(translate, move_to)이 '방 경계 초과(OUT_OF_ROOM)' 하나 때문에만 거부된 경우
    - 물체를 방 안쪽 가장 가까운 위치로 옮긴 move_to 를 만든다 (x, z 만 조정, 높이는 그대로)
    - 그 대안을 **같은 검증기**로 다시 검사해, 통과할 때만 제시한다 (관통·받침 문제가 남으면 제시 안 함)
    - 적용은 사용자가 고를 때만 한다

본실험 150건과 장면 정보 제거 실험에는 쓰이지 않았다.
"""

from __future__ import annotations

import commands as cmdlib
import validator as vmod

MOVE_TYPES = ("translate", "move_to")
MARGIN_M = 0.002        # 벽과 띄울 간격 2mm. 반올림 때문에 경계를 넘지 않게 한다.


def propose(scene, command: dict, result, v: vmod.Validator, margin: float = MARGIN_M):
    """거부 결과(result)를 보고 대안 명령을 만든다. 없으면 None.

    반환: {"command": 대안 move_to, "message": 사람이 읽을 설명, "check": 재검사 결과}
    """
    if result is None or result.allowed:
        return None
    cmd = cmdlib.validate_structure(command)
    if cmd["type"] not in MOVE_TYPES:
        return None
    if set(result.codes) != {"OUT_OF_ROOM"}:
        return None                                   # 다른 문제가 섞여 있으면 손대지 않는다
    sim, _ = v.simulate(scene.objects, cmd)
    moved = next(o for o in sim if o["id"] == cmd["object_id"])
    lo, hi = vmod._aabb(moved)
    room = scene.room
    hw, hd = room["width"] / 2.0, room["depth"] / 2.0
    if "height" in room and hi[1] > room["height"]:
        return None                                   # 천장 초과는 위치로 해결할 수 없다
    half_w = (hi[0] - lo[0]) / 2.0
    half_d = (hi[2] - lo[2]) / 2.0
    if half_w > hw or half_d > hd:
        return None                                   # 방보다 큰 물체
    x, y, z = moved["position"]
    nx = min(max(x, -hw + half_w + margin), hw - half_w - margin)
    nz = min(max(z, -hd + half_d + margin), hd - half_d - margin)
    alt = {"type": "move_to", "object_id": cmd["object_id"],
           "position": [round(nx, 4), round(y, 4), round(nz, 4)]}
    check = v.check(scene, alt)
    if not check.allowed:
        return None
    side = []
    if abs(nx - x) > 1e-9:
        side.append("오른쪽 벽" if nx > 0 else "왼쪽 벽")
    if abs(nz - z) > 1e-9:
        side.append("앞쪽 벽" if nz > 0 else "뒤쪽 벽")
    msg = (f"대안: {cmd['object_id']} 를 {'·'.join(side)}에 붙인 위치 "
           f"({nx:.2f}, {y:.2f}, {nz:.2f}) 로 옮길 수 있습니다")
    return {"command": alt, "message": msg, "check": check}


def selftest() -> bool:
    import scene as scene_mod
    print("=" * 62)
    print("alternatives selftest (GPU·API 불필요)")
    print("=" * 62)
    fails = []

    def check(label, cond, extra=""):
        print(f"  {label:44s} -> {'PASS' if cond else 'FAIL'} {extra}")
        if not cond:
            fails.append(label)

    sc = scene_mod.Scene.load("assets_resolved.json")
    v = vmod.Validator(sc.room)

    c1 = {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 3.0}
    a1 = propose(sc, c1, v.check(sc, c1), v)
    check("[1] 오른쪽 벽 밖 -> 오른쪽 벽에 붙인 대안", a1 is not None
          and 1.99 <= vmod._aabb({**sc.get('chair_01'), 'position': a1['command']['position']})[1][0] <= 2.0,
          a1["message"] if a1 else "")
    check("[2] 대안은 검증기를 통과", a1 is not None and a1["check"].allowed)

    c2 = {"type": "translate", "object_id": "plant_01", "axis": "z", "amount_m": 2.5}
    a2 = propose(sc, c2, v.check(sc, c2), v)
    check("[3] 앞쪽 벽 밖 -> 앞쪽 벽 대안", a2 is not None and "앞쪽 벽" in a2["message"],
          a2["message"] if a2 else "")

    c3 = {"type": "move_to", "object_id": "chair_01", "position": [0.0, 0.0, -1.0]}
    check("[4] 관통(COLLISION)에는 대안 없음", propose(sc, c3, v.check(sc, c3), v) is None)

    c4 = {"type": "scale", "object_id": "chair_01", "factor": 4.0}
    check("[5] 이동이 아닌 명령에는 대안 없음", propose(sc, c4, v.check(sc, c4), v) is None)

    # 대안 위치에 다른 물체가 있으면 제시하지 않는다: 화분을 오른쪽 벽 쪽 의자 자리 근처로 먼저 옮겨 둔다
    sc2 = scene_mod.Scene.load("assets_resolved.json")
    sc2.apply({"type": "move_to", "object_id": "plant_01", "position": [1.80, 0.0, 0.0]})
    a5 = propose(sc2, c1, v.check(sc2, c1), v)
    check("[6] 대안 자리에 물체가 있으면 제시 안 함", a5 is None)

    c6 = {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5}
    check("[7] 통과한 명령에는 대안 없음", propose(sc, c6, v.check(sc, c6), v) is None)
    print("\n" + ("ALL PASS" if not fails else f"FAIL: {fails}"))
    return not fails


if __name__ == "__main__":
    selftest()
