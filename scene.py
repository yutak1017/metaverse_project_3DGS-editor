"""
scene.py — 장면 상태 관리, 명령 적용, 되돌리기, 렌더링.

메타버스컴퓨팅 기말 프로젝트 / 2단계

핵심 설계
---------
1. **에셋은 한 번만 불러온다.** 정규화된 Gaussians 를 메모리에 들고 있고,
   명령이 올 때마다 변환만 새로 적용한다. 매번 20MB 짜리 .ply 를 다시 읽으면
   응답 시간 지표가 무의미해진다.

2. **회전은 객체 중심.** normalize_asset 이 xz 중심을 원점에 두므로,
   회전 후 이동하면 제자리 회전이 된다. 월드 원점 기준으로 돌리면 물체가
   통째로 끌려가서 "의자를 90도 돌려줘"가 성립하지 않는다.

3. **상태와 기하는 분리.** 상태는 작은 dict (위치/회전/배율/표시여부)라
   스냅샷을 쌓아도 가볍다. 되돌리기가 이것 덕에 간단해진다.

사용법
------
    python scene.py selftest      # GPU 없이 상태 로직 검증
    python scene.py demo          # 명령 몇 개 실행하고 렌더링 (GPU 필요)

    from scene import Scene
    sc = Scene.load("assets_resolved.json")
    sc.apply({"type": "translate", "object_id": "chair_01",
              "axis": "x", "amount_m": 0.5})
    sc.render("after.png")
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time

import numpy as np

import commands as cmdlib
import gs_ops
from commands import CommandError
from gs_ops import (load_ply, merge, normalize_asset, room_shell, rot_y, sanitize,
                    tint, transform)

UNDO_LIMIT = 50


class Scene:
    """방 하나와 그 안의 객체들."""

    def __init__(self, room: dict, objects: list[dict], asset_dir: str = "."):
        self.room = room
        self.objects = objects          # 상태 dict 리스트 (순서 유지)
        self.asset_dir = asset_dir
        self._geom: dict[str, object] = {}   # id -> 정규화된 Gaussians (지연 로딩)
        self.show_room = True                # 바닥·벽 렌더 (객체가 아니라 명령 대상이 아님)
        self._room_geom = {}                 # sh_k -> Gaussians
        self._undo: list[list[dict]] = []
        self.log: list[dict] = []

    # -- 생성 ---------------------------------------------------------------
    @classmethod
    def load(cls, path: str = "assets_resolved.json", asset_dir: str = ".") -> "Scene":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        objects = []
        for a in data["assets"]:
            pos = [float(v) for v in a.get("position", [0, 0, 0])]
            rot = float(a.get("rotation_y", 0.0))
            objects.append({
                "id": a["id"],
                "name": a["name"],
                "file": a["file"],
                "height_m": float(a["dims_m"][1]),
                "dims_m": [float(v) for v in a["dims_m"]],
                "up_axis": a.get("up_axis", "-y"),
                "position": pos,
                "rotation_y": rot,
                "scale": 1.0,
                "visible": True,
                "initial": {"position": list(pos), "rotation_y": rot, "scale": 1.0},
            })
        return cls(data["room"], objects, asset_dir)

    # -- 조회 ---------------------------------------------------------------
    def get(self, object_id: str) -> dict | None:
        for o in self.objects:
            if o["id"] == object_id:
                return o
        return None

    def visible(self) -> list[dict]:
        return [o for o in self.objects if o["visible"]]

    def current_dims(self, obj: dict) -> tuple[float, float, float]:
        """배율이 반영된 현재 치수."""
        s = obj["scale"]
        w, h, d = obj["dims_m"]
        return w * s, h * s, d * s

    def aabb(self, obj: dict) -> tuple[np.ndarray, np.ndarray]:
        """현재 상태의 축정렬 경계상자. 회전은 90도 단위로만 반영한다.

        임의 각도의 정확한 경계는 회전된 상자의 외접 AABB 라 더 커진다.
        여기서는 90도 배수일 때 가로/깊이를 맞바꾸고, 그 외에는 보수적으로
        대각선 길이를 쓴다. 검증기가 이 값을 쓰므로 과소평가하면 안 된다.
        """
        w, h, d = self.current_dims(obj)
        deg = obj["rotation_y"] % 360.0
        if abs(deg % 90.0) < 1e-6:
            if abs(deg % 180.0 - 90.0) < 1e-6:
                w, d = d, w
        else:
            diag = float(np.hypot(w, d))
            w = d = diag
        cx, cy, cz = obj["position"]
        lo = np.array([cx - w / 2, cy, cz - d / 2])
        hi = np.array([cx + w / 2, cy + h, cz + d / 2])
        return lo, hi

    # -- 명령 ---------------------------------------------------------------
    def apply(self, command: dict, record: bool = True) -> dict:
        """명령 하나를 적용. 실패하면 CommandError 를 올리고 상태는 그대로.

        반환: {"ok", "message", "elapsed_ms", ...}
        """
        t0 = time.perf_counter()

        cmd = cmdlib.validate_structure(command)   # 구조 검사 (기본/제안 공통)
        if cmdlib.is_deferral(cmd):
            # 수행 보류: 장면을 바꾸지 않고, 되돌리기 기록도 남기지 않는다
            return {
                "command": cmd,
                "ok": True,
                "deferred": True,
                "message": cmdlib.describe(cmd),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        obj = self.get(cmd["object_id"])
        if obj is None:
            known = ", ".join(o["id"] for o in self.objects) or "(없음)"
            raise CommandError(
                "UNKNOWN_OBJECT",
                f"'{cmd['object_id']}' 는 장면에 없다. 있는 객체: {known}",
            )
        if not obj["visible"] and cmd["type"] not in ("reset",):
            raise CommandError(
                "OBJECT_REMOVED",
                f"'{cmd['object_id']}' 는 삭제된 상태다. reset 으로 되살릴 수 있다",
            )

        snapshot = copy.deepcopy(self.objects)
        new_state = cmdlib.apply_to_state(obj, cmd)

        idx = self.objects.index(obj)
        self.objects[idx] = new_state

        if record:
            self._undo.append(snapshot)
            if len(self._undo) > UNDO_LIMIT:
                self._undo.pop(0)

        elapsed = (time.perf_counter() - t0) * 1000.0
        entry = {
            "command": cmd,
            "ok": True,
            "message": cmdlib.describe(cmd),
            "elapsed_ms": round(elapsed, 3),
        }
        self.log.append(entry)
        return entry

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.objects = self._undo.pop()
        self.log.append({"command": {"type": "undo"}, "ok": True, "message": "되돌리기"})
        return True

    # -- 기하 ---------------------------------------------------------------
    def _geometry(self, obj: dict):
        """정규화된 Gaussians 를 가져온다 (최초 1회만 디스크 접근)."""
        key = obj["id"]
        if key not in self._geom:
            path = os.path.join(self.asset_dir, obj["file"])
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} 가 없다 ({key})")
            g = sanitize(load_ply(path), verbose=False)
            self._geom[key] = normalize_asset(
                g, target_height_m=obj["height_m"], up_axis=obj["up_axis"]
            )
        return self._geom[key]

    def placed(self, obj: dict):
        """객체 하나를 현재 상태대로 배치한 Gaussians. build 와 정밀성 측정이 같이 쓴다.

        순서: 배율 -> 회전(객체 중심) -> 이동 -> 색
        """
        g = self._geometry(obj)
        if obj["scale"] != 1.0:
            g = transform(g, s=obj["scale"])
        if obj["rotation_y"]:
            g = transform(g, R=rot_y(obj["rotation_y"]))   # 객체 중심 회전
        g = transform(g, t=np.asarray(obj["position"], dtype=np.float64))
        if obj.get("color") is not None:
            g = tint(g, obj["color"])                        # 객체 전체 색 변경
        return g

    def visible_walls(self, eye) -> tuple:
        """카메라와 방 사이를 가리는 벽은 뺀다 (인형의 집 단면 방식).

        벽이 앞뒷면 구분 없이 불투명하므로, 카메라가 벽 바깥에 있으면 그 벽이
        방 안을 통째로 가린다. 정면 카메라에서는 바닥·뒷벽·양옆 벽이 모두 남는다.
        """
        hw, hd = self.room["width"] / 2.0, self.room["depth"] / 2.0
        x, y, z = (float(v) for v in eye)
        walls = []
        if y > 0:
            walls.append("floor")
        if z > -hd:
            walls.append("back")
        if x > -hw:
            walls.append("left")
        if x < hw:
            walls.append("right")
        return tuple(walls)

    def room_geometry(self, sh_k: int = 0, walls=("floor", "back", "left", "right")):
        """바닥·벽 가우시안 (방 크기가 바뀌지 않으므로 벽 조합별로 한 번 만들어 재사용)."""
        key = (sh_k, tuple(walls))
        if key not in self._room_geom:
            r = self.room
            self._room_geom[key] = room_shell(r["width"], r["depth"], r.get("height", 2.6),
                                              walls=tuple(walls), sh_k=sh_k)
        return self._room_geom[key]

    def build(self, eye=None):
        """현재 상태대로 배치된 하나의 Gaussians 장면을 만든다."""
        parts = [self.placed(obj) for obj in self.visible()]
        if self.show_room:
            if eye is None:
                eye = self.camera()[0]                     # 기본은 정면 카메라 기준
            walls = self.visible_walls(eye)
            if walls:
                parts.append(self.room_geometry(parts[0].f_rest.shape[2] if parts else 0,
                                                walls))
        if not parts:
            raise RuntimeError("보이는 객체가 없다")
        return merge(parts)

    def camera(self, view: str = "front", azim: float = 25.0, elev: float = 15.0):
        """고정 카메라 (eye, target). render·pipeline·measure 가 같은 값을 쓴다.

        front (기본): 방 정면 가운데, 앞벽 바깥 3.25m·높이 2.0m 에서 안쪽을 내려다본다.
            방에서 물건이 놓일 수 있는 범위(x ±2, z -2.5~+2.0, 높이 0~1m)와
            뒷벽 윗모서리가 화면 가장자리 30px 안쪽에 모두 들어오도록 계산한 위치다
            (4.0 x 5.0m 방, 세로 화각 45도, 1000x750 기준).
            11/18 이전 카메라는 오른쪽 벽 바로 옆에 있어 오른쪽 벽이 보이지 않았다.
        orbit: 방 중심을 도는 카메라. 영상의 둘러보기 장면용.
        """
        import render as rnd
        if view == "front":
            hd = self.room["depth"] / 2.0
            eye = np.array([0.0, 2.0, hd + 3.25])
            target = np.array([0.0, 0.7, -0.2 * self.room["depth"]])
            return eye, target
        if view == "orbit":
            span = max(self.room["width"], self.room["depth"])
            center = np.array([0.0, 0.45, 0.0])
            eye = rnd.orbit_eye(center, radius=span * 1.3, azim_deg=azim, elev_deg=elev)
            return eye, center
        raise ValueError("view 는 'front' 또는 'orbit'")

    def render(self, path: str, width: int = 1000, height: int = 750,
               azim: float = 25.0, elev: float = 15.0, view: str = "front") -> dict:
        """현재 장면을 이미지로 저장. 방 전체가 들어오는 고정 카메라를 쓴다.

        카메라를 방 기준으로 고정해야 명령 전후 비교가 가능하다.
        물체를 따라다니면 뭐가 움직였는지 알 수 없다.
        """
        import render as rnd

        t0 = time.perf_counter()
        eye, center = self.camera(view, azim, elev)
        scene = self.build(eye)
        img = rnd.render(scene, eye=eye, target=center, width=width, height=height)
        rnd.save_png(img, path)
        return {
            "path": path,
            "gaussians": int(scene.count),
            "render_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # -- 직렬화 -------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "room": self.room,
            "objects": [
                {k: v for k, v in o.items() if k != "initial"} | {"initial": o["initial"]}
                for o in self.objects
            ],
        }

    def save_state(self, path: str = "scene_state.json") -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.state_dict(), f, ensure_ascii=False, indent=2)

    def describe_for_llm(self) -> str:
        """LLM 프롬프트에 넣을 장면 설명. 4단계에서 쓴다.

        LLM 이 "화분 옆으로"를 계산하려면 지금 뭐가 어디 있는지 알아야 한다.
        """
        r = self.room
        hw, hd = r['width'] / 2.0, r['depth'] / 2.0
        walls = (f"벽 위치: 왼쪽 벽 x = {-hw:.2f}, 오른쪽 벽 x = {hw:+.2f}, "
                 f"앞쪽 벽 z = {hd:+.2f}, 뒤쪽 벽 z = {-hd:.2f}, 바닥 y = 0")
        if r.get('height'):
            walls += f", 천장 y = {r['height']:.2f}"
        lines = [f"방 크기: 가로 {r['width']}m, 깊이 {r['depth']}m (바닥 중앙이 원점)",
                 walls,
                 "좌표: +X 오른쪽, +Z 앞(보는 사람 쪽), +Y 위. 단위는 미터.",
                 "위치는 (x, z), 크기는 가로(x) x 높이(y) x 깊이(z). 바닥이 아닌 곳에 놓인 물체만 '놓인 높이'를 적는다.",
                 "", "현재 객체:"]
        for o in self.objects:
            if not o["visible"]:
                lines.append(f"- {o['id']} ({o['name']}): 삭제됨")
                continue
            w, h, d = self.current_dims(o)
            p = o["position"]
            color = (f", 색 RGB({o['color'][0]}, {o['color'][1]}, {o['color'][2]})"
                     if o.get("color") is not None else "")
            lifted = f", 놓인 높이 y = {p[1]:.2f}" if abs(p[1]) > 1e-6 else ""
            lines.append(
                f"- {o['id']} ({o['name']}): 위치 ({p[0]:.2f}, {p[2]:.2f}){lifted}, "
                f"회전 {o['rotation_y']:.0f}도, 크기 {w:.2f}x{h:.2f}x{d:.2f}m{color}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
def _fake_scene() -> Scene:
    """GPU/에셋 없이 상태 로직만 검증하기 위한 가짜 장면."""
    room = {"width": 4.0, "depth": 5.0, "height": 2.6}
    objs = []
    for oid, name, pos, dims in (
        ("chair_01", "의자", [-0.7, 0.0, 0.0], [0.53, 0.90, 0.55]),
        ("plant_01", "화분", [0.7, 0.0, 0.3], [0.28, 0.40, 0.27]),
    ):
        objs.append({
            "id": oid, "name": name, "file": f"{oid}.ply",
            "height_m": dims[1], "dims_m": dims, "up_axis": "-y",
            "position": list(pos), "rotation_y": 0.0, "scale": 1.0, "visible": True,
            "initial": {"position": list(pos), "rotation_y": 0.0, "scale": 1.0},
        })
    return Scene(room, objs)


def selftest() -> bool:
    print("=" * 62)
    print("scene selftest (GPU 불필요 — 상태 로직만)")
    print("=" * 62)
    failures = []

    # --- 1. 명령 적용 -----------------------------------------------------
    print("\n[1] 명령 적용과 상태 반영")
    sc = _fake_scene()
    sc.apply({"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5})
    ch = sc.get("chair_01")
    print(f"  의자 위치 {ch['position']} (기대 [-0.2, 0.0, 0.0])")
    if ch["position"] == [-0.2, 0.0, 0.0]:
        print("  -> PASS")
    else:
        failures.append("apply")

    # --- 2. 되돌리기 -------------------------------------------------------
    print("\n[2] 되돌리기")
    sc.apply({"type": "rotate", "object_id": "chair_01", "degrees": 90})
    before = sc.get("chair_01")["rotation_y"]
    sc.undo()
    after = sc.get("chair_01")["rotation_y"]
    print(f"  회전 {before}도 -> 되돌림 -> {after}도 (기대 0.0)")
    if before == 90.0 and after == 0.0:
        print("  -> PASS")
    else:
        failures.append("undo")

    # --- 3. 없는 객체 ------------------------------------------------------
    print("\n[3] 없는 객체는 UNKNOWN_OBJECT 로 거부")
    try:
        sc.apply({"type": "rotate", "object_id": "desk_01", "degrees": 90})
        print("  FAIL: 통과해버렸다")
        failures.append("unknown_object")
    except CommandError as e:
        print(f"  [{e.code}] {e.message}")
        if e.code != "UNKNOWN_OBJECT":
            failures.append("unknown_object_code")
        else:
            print("  -> PASS")

    # --- 4. 실패해도 상태는 그대로 -----------------------------------------
    print("\n[4] 명령이 실패해도 장면은 변하지 않는다")
    snap = copy.deepcopy(sc.objects)
    for bad in ({"type": "fly", "object_id": "chair_01"},
                {"type": "scale", "object_id": "chair_01", "factor": 99}):
        try:
            sc.apply(bad)
        except CommandError:
            pass
    same = sc.objects == snap
    print(f"  상태 동일: {same}")
    if same:
        print("  -> PASS")
    else:
        failures.append("atomic")

    # --- 5. 삭제와 복원 ----------------------------------------------------
    print("\n[5] 삭제 후 reset 으로 복원")
    sc.apply({"type": "remove", "object_id": "plant_01"})
    n_after_remove = len(sc.visible())
    sc.apply({"type": "reset", "object_id": "plant_01"})
    n_after_reset = len(sc.visible())
    print(f"  보이는 객체 삭제후 {n_after_remove}개 -> 복원후 {n_after_reset}개")
    if n_after_remove == 1 and n_after_reset == 2:
        print("  -> PASS")
    else:
        failures.append("remove_reset")

    # --- 6. AABB 가 회전을 반영하는가 --------------------------------------
    print("\n[6] AABB 회전 반영 (검증기가 이 값을 쓴다)")
    sc2 = _fake_scene()
    ch = sc2.get("chair_01")
    lo0, hi0 = sc2.aabb(ch)
    w0, d0 = hi0[0] - lo0[0], hi0[2] - lo0[2]
    sc2.apply({"type": "rotate", "object_id": "chair_01", "degrees": 90})
    lo1, hi1 = sc2.aabb(sc2.get("chair_01"))
    w1, d1 = hi1[0] - lo1[0], hi1[2] - lo1[2]
    print(f"  회전 전 가로 {w0:.3f} 깊이 {d0:.3f}")
    print(f"  회전 후 가로 {w1:.3f} 깊이 {d1:.3f}  (맞바뀌어야 한다)")
    if abs(w1 - d0) < 1e-6 and abs(d1 - w0) < 1e-6:
        print("  -> PASS")
    else:
        failures.append("aabb_rotate")

    # --- 7. 배율이 치수에 반영되는가 ---------------------------------------
    print("\n[7] 배율이 치수에 반영")
    sc3 = _fake_scene()
    sc3.apply({"type": "scale", "object_id": "chair_01", "factor": 2.0})
    w, h, d = sc3.current_dims(sc3.get("chair_01"))
    print(f"  2배 후 {w:.2f} x {h:.2f} x {d:.2f} m (기대 1.06 x 1.80 x 1.10)")
    if abs(h - 1.80) < 1e-6:
        print("  -> PASS")
    else:
        failures.append("scale_dims")

    # --- 8. LLM 용 장면 설명 ------------------------------------------------
    print("\n[8] LLM 프롬프트용 장면 설명")
    print("  " + "\n  ".join(_fake_scene().describe_for_llm().split("\n")))

    # --- 방 벽: 카메라 쪽 벽은 빠진다 -----------------------------------------
    print("\n[벽] 카메라와 방 사이의 벽은 그리지 않는다")
    sc = _fake_scene()
    front = sc.visible_walls(sc.camera()[0])
    side = sc.visible_walls(sc.camera("orbit", 60, 20)[0])
    ok = front == ("floor", "back", "left", "right") and "right" not in side and "back" in side
    print(f"  정면 {front} / 오른쪽 바깥 {side}  -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("walls")

    print("\n" + "=" * 62)
    print(f"FAIL — {sorted(set(failures))}" if failures else "ALL PASS")
    print("=" * 62)
    return not failures


def demo() -> None:
    """실제 에셋으로 명령 몇 개를 실행하고 단계별 이미지를 남긴다. GPU 필요."""
    sc = Scene.load("assets_resolved.json")
    print("장면 로드")
    print(sc.describe_for_llm())

    print("\n초기 상태 렌더링")
    print("  ", sc.render("step_0_initial.png"))

    steps = [
        ({"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.6},
         "step_1_moved.png"),
        ({"type": "rotate", "object_id": "chair_01", "degrees": 45},
         "step_2_rotated.png"),
        ({"type": "move_to", "object_id": "plant_01", "position": [-1.2, 0.0, -0.4]},
         "step_3_plant_moved.png"),
        ({"type": "remove", "object_id": "plant_01"},
         "step_4_plant_removed.png"),
    ]
    for cmd, out in steps:
        r = sc.apply(cmd)
        print(f"\n{r['message']}  ({r['elapsed_ms']:.2f} ms)")
        print("  ", sc.render(out))

    print("\n되돌리기 x2")
    sc.undo(); sc.undo()
    print("  ", sc.render("step_5_undone.png"))

    sc.save_state()
    print("\nscene_state.json 저장")
    print("\n" + sc.describe_for_llm())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo()
    else:
        sys.exit(0 if selftest() else 1)
