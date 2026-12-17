"""
build_room.py — 에셋들을 실측 크기로 정규화해서 하나의 방 장면으로 합친다.

메타버스컴퓨팅 기말 프로젝트 / 1단계

하는 일
-------
1. assets.json 카탈로그를 읽는다
2. 각 에셋을 불러와 sanitize -> up_axis 교정 -> 지정한 실제 높이로 스케일
3. 지정한 위치에 배치하고 하나로 병합
4. 병합 장면을 room.ply 로 저장
5. (GPU 있으면) 렌더링해서 room_view_*.png 저장
6. 실제 치수가 채워진 assets_resolved.json 을 쓴다
   -> LLM 프롬프트와 충돌 검사기가 이 파일을 먹는다

사용법
------
    python build_room.py check          # GPU 없이 데이터만 검증
    python build_room.py build          # 병합 + 저장 + 렌더링
    python build_room.py build --no-render

assets.json 형식
----------------
    {
      "room": {"width": 4.0, "depth": 5.0, "height": 2.6},
      "assets": [
        {"id": "chair_01", "name": "의자", "file": "chair.ply",
         "height_m": 0.90, "up_axis": "-y",
         "position": [0.0, 0.0, 0.0], "rotation_y": 0.0}
      ]
    }

좌표 규약
---------
    +X = 오른쪽, +Y = 위, +Z = 앞(보는 사람 쪽) / 이동 단위 = 미터
    position 은 물체 바닥 중심의 위치다 (y=0 이면 바닥에 놓임)
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

import gs_ops
from gs_ops import load_ply, merge, normalize_asset, rot_y, sanitize, save_ply, transform

CATALOG = "assets.json"
RESOLVED = "assets_resolved.json"
MERGED = "room.ply"


# ---------------------------------------------------------------------------
def default_catalog() -> dict:
    """assets.json 이 없을 때 쓸 기본 카탈로그."""
    return {
        "room": {"width": 4.0, "depth": 5.0, "height": 2.6},
        "assets": [
            {
                "id": "chair_01", "name": "의자", "file": "chair.ply",
                "height_m": 0.90, "up_axis": "-y",
                "position": [-0.7, 0.0, 0.0], "rotation_y": 0.0,
            },
            {
                "id": "plant_01", "name": "화분", "file": "flower.ply",
                "height_m": 0.40, "up_axis": "-y",
                "position": [0.7, 0.0, 0.3], "rotation_y": 0.0,
            },
            {
                # 11/18 추가. TRELLIS 결과가 사진보다 옆으로 넓게(1.64 : 1 : 0.82) 나와
                # 선반 달린 낮은 거실 탁자로 쓴다. 높이 0.5m -> 0.82 x 0.50 x 0.41m
                "id": "table_01", "name": "탁자", "file": "table.ply",
                "height_m": 0.50, "up_axis": "-y",
                "position": [0.0, 0.0, -1.0], "rotation_y": 0.0,
            },
        ],
    }


def load_catalog(path: str = CATALOG) -> dict:
    if not os.path.exists(path):
        cat = default_catalog()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cat, f, ensure_ascii=False, indent=2)
        print(f"{path} 가 없어서 기본값으로 만들었다. 필요하면 수정하고 다시 실행.")
        return cat
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
def prepare(entry: dict, verbose: bool = True):
    """에셋 하나를 불러와 실측 크기로 정규화하고, 원점 기준으로 세워서 반환.

    배치(위치/회전)는 하지 않는다. 그건 place() 가 한다.
    정규화 결과는 바닥 y=0, xz 중심이 원점이다.
    """
    path = entry["file"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} 가 없다 ({entry['id']})")

    g = sanitize(load_ply(path), verbose=False)
    raw_w, raw_h, raw_d = gs_ops.asset_dims(g)

    norm = normalize_asset(
        g,
        target_height_m=float(entry["height_m"]),
        up_axis=entry.get("up_axis", "-y"),
    )
    w, h, d = gs_ops.asset_dims(norm)

    if verbose:
        print(f"  [{entry['id']}] {entry['name']}  ({entry['file']})")
        print(f"      가우시안 {g.count:,}개 / SH degree {g.sh_degree}")
        print(f"      원본 비율 {raw_w/raw_h:.2f} : 1.00 : {raw_d/raw_h:.2f}")
        print(f"      실측 크기 {w:.3f} x {h:.3f} x {d:.3f} m")

    return norm, (w, h, d)


def place(g, position, rotation_y: float = 0.0):
    """정규화된 에셋을 방 안의 자리에 놓는다.

    회전은 **객체 중심** 기준이다. 월드 원점 기준으로 돌리면 물체가
    통째로 끌려가서 "제자리에서 돌려줘"가 성립하지 않는다.
    정규화 결과가 이미 xz 중심 원점이므로, 회전 후 이동하면 된다.
    """
    out = g
    if rotation_y:
        out = transform(out, R=rot_y(float(rotation_y)))
    return transform(out, t=np.asarray(position, dtype=np.float64))


# ---------------------------------------------------------------------------
def build(catalog: dict, do_render: bool = True) -> None:
    room = catalog["room"]
    print(f"방 크기: {room['width']} x {room['depth']} m (높이 {room['height']} m)\n")

    print("에셋 준비")
    placed, resolved = [], []
    for entry in catalog["assets"]:
        norm, (w, h, d) = prepare(entry)
        obj = place(norm, entry.get("position", [0, 0, 0]), entry.get("rotation_y", 0.0))
        placed.append(obj)

        lo, hi = gs_ops.robust_aabb(obj)
        resolved.append({
            "id": entry["id"],
            "name": entry["name"],
            "file": entry["file"],
            "dims_m": [round(float(w), 3), round(float(h), 3), round(float(d), 3)],
            "position": [round(float(v), 3) for v in entry.get("position", [0, 0, 0])],
            "rotation_y": float(entry.get("rotation_y", 0.0)),
            "aabb_lo": [round(float(v), 3) for v in lo],
            "aabb_hi": [round(float(v), 3) for v in hi],
            "gaussians": int(obj.count),
        })
        print(f"      배치 위치 {resolved[-1]['position']}  회전 {resolved[-1]['rotation_y']:.0f}도")
        print()

    # --- 방 경계를 벗어난 물체가 있는지 ---------------------------------
    print("방 경계 검사")
    hw, hd = room["width"] / 2.0, room["depth"] / 2.0
    any_out = False
    for r in resolved:
        lo, hi = r["aabb_lo"], r["aabb_hi"]
        out = lo[0] < -hw or hi[0] > hw or lo[2] < -hd or hi[2] > hd
        mark = "  <-- 벗어남" if out else ""
        any_out |= out
        print(f"  {r['id']:10s} x[{lo[0]:+.2f},{hi[0]:+.2f}] z[{lo[2]:+.2f},{hi[2]:+.2f}]{mark}")
    if not any_out:
        print("  전부 방 안에 있다")

    # --- 물체끼리 겹치는지 (AABB) ---------------------------------------
    print("\n충돌 검사 (AABB)")
    found = False
    for i in range(len(resolved)):
        for j in range(i + 1, len(resolved)):
            a, b = resolved[i], resolved[j]
            ov = []
            for ax in (0, 1, 2):
                lo = max(a["aabb_lo"][ax], b["aabb_lo"][ax])
                hi = min(a["aabb_hi"][ax], b["aabb_hi"][ax])
                ov.append(max(0.0, hi - lo))
            vol = ov[0] * ov[1] * ov[2]
            if vol > 1e-9:
                found = True
                print(f"  {a['id']} <-> {b['id']} 겹침 부피 {vol:.4f} m^3")
    if not found:
        print("  겹치는 물체 없음")

    # --- 병합 -------------------------------------------------------------
    scene = merge(placed)
    lo, hi = gs_ops.robust_aabb(scene)
    print(f"\n병합: 가우시안 {scene.count:,}개")
    print(f"  장면 범위 x[{lo[0]:+.2f},{hi[0]:+.2f}] y[{lo[1]:+.2f},{hi[1]:+.2f}] z[{lo[2]:+.2f},{hi[2]:+.2f}]")

    save_ply(MERGED, scene)
    size_mb = os.path.getsize(MERGED) / 1e6
    print(f"  저장: {MERGED} ({size_mb:.1f} MB)")

    with open(RESOLVED, "w", encoding="utf-8") as f:
        json.dump({"room": room, "assets": resolved}, f, ensure_ascii=False, indent=2)
    print(f"  저장: {RESOLVED}  (LLM 프롬프트/검증기가 쓸 카탈로그)")

    if not do_render:
        print("\n--no-render 라서 렌더링은 건너뜀")
        return

    # --- 렌더링 -----------------------------------------------------------
    print("\n렌더링")
    import render

    center = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0])
    radius = max(float(np.linalg.norm(hi - lo)) * 1.6, 2.5)

    views = [("room_view_front.png", 20.0, 12.0),
             ("room_view_side.png", 80.0, 15.0),
             ("room_view_top.png", 35.0, 55.0)]
    for fname, az, el in views:
        eye = render.orbit_eye(center, radius, az, el)
        img = render.render(scene, eye=eye, target=center, width=1000, height=750)
        ink = float((img.astype(np.float32).std(axis=2) > 2).mean())
        print(f"  방위각 {az:.0f}도 고도 {el:.0f}도 / 물체가 덮은 비율 약 {ink*100:.1f}%")
        if ink < 0.001:
            print("    ** 화면이 거의 비었다")
        render.save_png(img, fname)


# ---------------------------------------------------------------------------
def check(catalog: dict) -> bool:
    """GPU 없이 되는 검증만. 파일 존재, 정규화, 비율 상식."""
    print("=" * 62)
    print("build_room check (GPU 불필요)")
    print("=" * 62)
    ok = True

    for entry in catalog["assets"]:
        print()
        if not os.path.exists(entry["file"]):
            print(f"  [{entry['id']}] {entry['file']} 없음  <-- FAIL")
            ok = False
            continue
        norm, (w, h, d) = prepare(entry)

        lo, hi = gs_ops.robust_aabb(norm)
        grounded = abs(lo[1]) < 1e-4
        centered = abs((lo[0] + hi[0]) / 2) < 1e-4 and abs((lo[2] + hi[2]) / 2) < 1e-4
        height_ok = abs(h - float(entry["height_m"])) < 1e-3
        print(f"      바닥 접지 {'ok' if grounded else 'FAIL'} (y_min={lo[1]:.2e})")
        print(f"      중심 정렬 {'ok' if centered else 'FAIL'}")
        print(f"      목표 높이 {'ok' if height_ok else 'FAIL'}")

        # 가로세로 비율이 터무니없으면 에셋이 뭉개진 것이다
        ratio = max(w, d) / h if h > 0 else 999
        if ratio > 4.0:
            print(f"      ** 비율이 이상하다 (가로/높이 {ratio:.1f}) — 에셋 품질 확인")
        ok &= grounded and centered and height_ok

    print("\n" + "=" * 62)
    print("ALL PASS" if ok else "FAIL")
    print("=" * 62)
    return ok


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    cat = load_catalog()
    cmd = argv[1]

    if cmd == "check":
        return 0 if check(cat) else 1
    if cmd == "build":
        build(cat, do_render="--no-render" not in argv)
        return 0

    print(f"알 수 없는 명령: {cmd}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
