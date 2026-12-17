"""measure.py — 조작 정밀성과 구간별 시간 측정 (11/22~23 항목)

정밀성 (GPU 불필요, 실제 에셋 필요)
  상태값이 아니라 **실제 가우시안 좌표**에서 잰다. 상태값은 명령값을 저장한 것이라
  상태값끼리 비교하면 자기 자신과 비교하는 셈이다.
  - 이동: 요청한 바닥 중심 vs 실제 바닥 중심 (robust AABB 의 xz 중심, y 최솟값)
  - 회전: 요청 각도 vs 실제 점들의 xz 평면 최소제곱 회전각 (+ 회전 중 중심이 흔들리는지)
  - 배율: 회전 0 에서 요청 배율 vs 실제 치수 비율 (가로·높이·깊이)

시간 (GPU 필요)
  워밍업 1회 후 N회 반복, 중앙값과 최댓값. 구간마다 torch.cuda.synchronize().
  CUDA 는 비동기라 동기화 없이 구간을 나누면 시간이 엉뚱한 구간에 붙는다.
  렌더: 조립 / CPU 전처리 / GPU 전송 / 래스터화 / 합성·GPU->CPU / PNG 저장(로컬·Drive)
  그 외: 검증기 check, 상태 적용
"""

from __future__ import annotations

import copy
import json
import os
import statistics
import time

import numpy as np

from gs_ops import robust_aabb


# ---------------------------------------------------------------------------
# 측정 함수 (GPU 불필요)
# ---------------------------------------------------------------------------
def floor_center(xyz: np.ndarray) -> np.ndarray:
    """robust AABB 기준 바닥 중심 (x 중심, y 최솟값, z 중심)."""
    lo = np.percentile(xyz, 1.0, axis=0)
    hi = np.percentile(xyz, 99.0, axis=0)
    return np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])


def dims(xyz: np.ndarray) -> np.ndarray:
    lo = np.percentile(xyz, 1.0, axis=0)
    hi = np.percentile(xyz, 99.0, axis=0)
    return hi - lo


def yaw_between(p0: np.ndarray, p1: np.ndarray) -> float:
    """p0 를 y축으로 돌려 p1 이 되는 각도(도). 두 배열은 같은 점 순서, 각자 중심 정렬.

    gs_ops.rot_y 규약: x' = c x + s z,  z' = -s x + c z
      -> sum(x' z - z' x) = s * sum(x^2 + z^2),  sum(x x' + z z') = c * sum(x^2 + z^2)
    """
    x0, z0 = p0[:, 0], p0[:, 2]
    x1, z1 = p1[:, 0], p1[:, 2]
    s = float(np.sum(x1 * z0 - z1 * x0))
    c = float(np.sum(x0 * x1 + z0 * z1))
    return float(np.degrees(np.arctan2(s, c)))


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


PRECISION_CASES = [
    ("이동 translate x +0.5", "chair_01",
     {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5}),
    ("이동 move_to (0.5, 0, -0.3)", "plant_01",
     {"type": "move_to", "object_id": "plant_01", "position": [0.5, 0.0, -0.3]}),
    ("회전 -90도", "chair_01", {"type": "rotate", "object_id": "chair_01", "degrees": -90}),
    ("회전 +45도", "chair_01", {"type": "rotate", "object_id": "chair_01", "degrees": 45}),
    ("회전 +30도", "plant_01", {"type": "rotate", "object_id": "plant_01", "degrees": 30}),
    ("배율 x2.0", "chair_01", {"type": "scale", "object_id": "chair_01", "factor": 2.0}),
    ("배율 x0.5", "plant_01", {"type": "scale", "object_id": "plant_01", "factor": 0.5}),
]


def precision(scene_path: str = "assets_resolved.json", cases=PRECISION_CASES,
              out: str | None = "precision.json") -> list[dict]:
    import scene as scene_mod
    base = scene_mod.Scene.load(scene_path)
    rows = []
    for label, oid, cmd in cases:
        sc = scene_mod.Scene.load(scene_path)
        sc._geom = base._geom                         # 에셋은 한 번만 읽는다
        obj0 = copy.deepcopy(sc.get(oid))
        p0 = sc.placed(sc.get(oid)).xyz.astype(np.float64)
        sc.apply(cmd)
        obj1 = sc.get(oid)
        p1 = sc.placed(obj1).xyz.astype(np.float64)
        row = {"case": label, "object": oid, "command": cmd}
        t = cmd["type"]
        if t in ("translate", "move_to"):
            want = np.asarray(obj1["position"], dtype=np.float64)
            got = floor_center(p1)
            err = got - want
            row.update(want=want.round(4).tolist(), got=got.round(4).tolist(),
                       err_xz_m=float(np.hypot(err[0], err[2])), err_y_m=float(err[1]))
        elif t == "rotate":
            c0 = np.asarray(obj0["position"], dtype=np.float64)
            c1 = np.asarray(obj1["position"], dtype=np.float64)
            est = yaw_between(p0 - c0, p1 - c1)
            fc0, fc1 = floor_center(p0), floor_center(p1)
            row.update(want_deg=float(cmd["degrees"]), got_deg=round(est, 4),
                       err_deg=round(abs(_wrap(est - cmd["degrees"])), 4),
                       center_drift_m=float(np.hypot(*(fc1 - fc0)[[0, 2]])))
        elif t == "scale":
            d0, d1 = dims(p0), dims(p1)
            ratio = d1 / d0
            row.update(want=float(cmd["factor"]), got_whd=ratio.round(4).tolist(),
                       err_max=float(np.max(np.abs(ratio - cmd["factor"]))),
                       floor_y_after=float(floor_center(p1)[1]))
        rows.append(row)
    if out:
        json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return rows


def print_precision(rows: list[dict]) -> None:
    print(f"{'항목':28s} {'결과'}")
    print("-" * 78)
    for r in rows:
        t = r["command"]["type"]
        if t in ("translate", "move_to"):
            msg = (f"요청 {r['want']} / 실제 바닥중심 {r['got']}  "
                   f"오차 xz {r['err_xz_m']*1000:.1f}mm, y {r['err_y_m']*1000:+.1f}mm")
        elif t == "rotate":
            msg = (f"요청 {r['want_deg']:+.0f}도 / 실제 {r['got_deg']:+.3f}도  "
                   f"오차 {r['err_deg']:.3f}도, 중심 흔들림 {r['center_drift_m']*1000:.1f}mm")
        else:
            msg = (f"요청 x{r['want']} / 실제 가로·높이·깊이 {r['got_whd']}  "
                   f"최대 오차 {r['err_max']:.4f}, 바닥 y {r['floor_y_after']*1000:+.1f}mm")
        print(f"{r['case']:28s} {msg}")


# ---------------------------------------------------------------------------
# 시간 (GPU)
# ---------------------------------------------------------------------------
def _stats(xs: list[float]) -> dict:
    return {"median_ms": round(statistics.median(xs), 3), "max_ms": round(max(xs), 3),
            "min_ms": round(min(xs), 3), "n": len(xs)}


def timing(scene_path: str = "assets_resolved.json", n: int = 10,
           width: int = 1000, height: int = 750, drive_dir: str = "frames",
           prep: str = "gpu", out: str | None = None) -> dict:
    """구간별 시간. prep="cpu" 는 예전 방식(numpy 전처리 후 전송),
    prep="gpu" 는 원본을 전송한 뒤 GPU 에서 전처리."""
    import torch
    from gsplat import rasterization
    import render as rnd
    import scene as scene_mod
    from validator import Validator

    sc = scene_mod.Scene.load(scene_path)
    eye, target = sc.camera()
    dev = torch.device("cuda")
    sync = torch.cuda.synchronize
    viewmat = torch.from_numpy(np.ascontiguousarray(rnd.look_at(eye, target)[None])).to(dev)
    K = torch.from_numpy(np.ascontiguousarray(
        rnd.intrinsics(45.0, width, height)[None])).to(dev)
    bg = torch.tensor((1.0, 1.0, 1.0), device=dev).view(1, 1, 3)
    up = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)

    keys = ["build", "prep", "h2d", "raster", "d2h", "save_local", "save_drive", "frame_total"]
    rec = {k: [] for k in keys}
    os.makedirs(drive_dir, exist_ok=True)

    def one(record: bool):
        T = {}
        t_all = time.perf_counter()
        t = time.perf_counter(); g = sc.build(); T["build"] = time.perf_counter() - t
        if prep == "cpu":
            t = time.perf_counter()
            arrs = rnd.to_render_tensors(g)
            T["prep"] = time.perf_counter() - t
            sync(); t = time.perf_counter()
            tt = [up(a) for a in arrs]
            sync(); T["h2d"] = time.perf_counter() - t
        else:
            sync(); t = time.perf_counter()
            raw = [up(a) for a in (g.xyz, g.rot, g.scale, g.opacity, g.f_dc)]
            sync(); T["h2d"] = time.perf_counter() - t
            t = time.perf_counter()
            q = raw[1]; nq = q.norm(dim=1, keepdim=True)
            tt = [raw[0], q / torch.where(nq == 0, torch.ones_like(nq), nq),
                  torch.exp(raw[2]), torch.sigmoid(raw[3]).reshape(-1),
                  (0.5 + rnd.SH_C0 * raw[4]).clamp(0.0, 1.0)]
            sync(); T["prep"] = time.perf_counter() - t
        t = time.perf_counter()
        colors, alphas, _ = rasterization(means=tt[0], quats=tt[1], scales=tt[2],
                                          opacities=tt[3], colors=tt[4], viewmats=viewmat,
                                          Ks=K, width=width, height=height)
        sync(); T["raster"] = time.perf_counter() - t
        t = time.perf_counter()
        col, alp = colors.detach(), alphas.detach()
        while col.dim() > 3: col = col[0]
        while alp.dim() > 3: alp = alp[0]
        if alp.dim() == 2: alp = alp.unsqueeze(-1)
        img = ((col + (1.0 - alp) * bg).clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        T["d2h"] = time.perf_counter() - t
        T["frame_total"] = time.perf_counter() - t_all
        from PIL import Image
        t = time.perf_counter(); Image.fromarray(img).save("/tmp/_timing.png")
        T["save_local"] = time.perf_counter() - t
        t = time.perf_counter(); Image.fromarray(img).save(os.path.join(drive_dir, "_timing.png"))
        T["save_drive"] = time.perf_counter() - t
        if record:
            for k in keys:
                rec[k].append(T[k] * 1000.0)

    one(False)                                       # 워밍업 (버림)
    for _ in range(n):
        one(True)

    v = Validator(sc.room)
    cmd = {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 0.5}
    vt, at = [], []
    for _ in range(200):
        t = time.perf_counter(); v.check(sc, cmd); vt.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); sc.apply(cmd); at.append((time.perf_counter() - t) * 1000)
        sc.undo()

    result = {k: _stats(rec[k]) for k in keys}
    result["validate"] = _stats(vt)
    result["apply"] = _stats(at)
    result["gaussians"] = int(sc.build().count)
    result["resolution"] = [width, height]
    result["gpu"] = torch.cuda.get_device_name(0)
    result["prep_mode"] = prep
    if out:
        json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return result


def compare_prep(scene_path: str = "assets_resolved.json", out_dir: str = "frames") -> dict:
    """같은 장면을 CPU 전처리와 GPU 전처리로 렌더해 결과가 같은지 본다.
    색 변경·회전된 상태도 포함해 비교한다."""
    import render as rnd
    import scene as scene_mod
    sc = scene_mod.Scene.load(scene_path)
    sc.apply({"type": "rotate", "object_id": "chair_01", "degrees": 45})
    sc.apply({"type": "set_color", "object_id": "plant_01", "rgb": [40, 80, 220]})
    g = sc.build()
    eye, target = sc.camera()
    a = rnd.render(g, eye=eye, target=target, width=1000, height=750, prep="cpu").astype(np.int16)
    b = rnd.render(g, eye=eye, target=target, width=1000, height=750, prep="gpu").astype(np.int16)
    d = np.abs(a - b)
    os.makedirs(out_dir, exist_ok=True)
    rnd.save_png(b.astype(np.uint8), os.path.join(out_dir, "compare_gpu_prep.png"))
    return {"max_px_diff": int(d.max()), "mean_px_diff": float(d.mean()),
            "pixels_diff_gt1": float((d.max(axis=2) > 1).mean())}


def print_timing(r: dict) -> None:
    names = [("build", "장면 조립"), ("prep", "전처리"), ("h2d", "GPU 전송"),
             ("raster", "래스터화"), ("d2h", "합성·GPU->CPU"), ("frame_total", "= 프레임 합계"),
             ("save_local", "PNG 저장(로컬)"), ("save_drive", "PNG 저장(Drive)"),
             ("validate", "검증기"), ("apply", "상태 적용")]
    print(f"[전처리 {r['prep_mode'].upper()}] {r['gpu']}, 가우시안 {r['gaussians']:,}, "
          f"{r['resolution'][0]}x{r['resolution'][1]}")
    print(f"{'구간':18s} {'중앙값':>10s} {'최댓값':>10s}  (n)")
    print("-" * 50)
    for k, name in names:
        s = r[k]
        print(f"{name:18s} {s['median_ms']:9.2f}ms {s['max_ms']:9.2f}ms  ({s['n']})")
    fps = 1000.0 / r["frame_total"]["median_ms"]
    print(f"\n렌더만으로 약 {fps:.1f} FPS (저장 제외)")


# ---------------------------------------------------------------------------
def selftest() -> bool:
    from gs_ops import rot_y, transform, Gaussians
    print("=" * 62)
    print("measure selftest (GPU 불필요, 합성 데이터)")
    print("=" * 62)
    failures = []
    rng = np.random.default_rng(7)
    n = 2000
    g = Gaussians(
        xyz=(rng.normal(size=(n, 3)) * [0.3, 0.4, 0.2] + [0, 0.4, 0]).astype(np.float32),
        normals=np.zeros((n, 3), np.float32), f_dc=np.zeros((n, 3), np.float32),
        f_rest=np.zeros((n, 3, 0), np.float32), opacity=np.zeros((n, 1), np.float32),
        scale=np.full((n, 3), -3.0, np.float32),
        rot=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)))
    p0 = g.xyz.astype(np.float64)

    print("\n[1] 회전각 추정 (gs_ops.rot_y 규약)")
    for deg in (30, -90, 45, 170):
        p1 = transform(g, R=rot_y(deg)).xyz.astype(np.float64)
        est = yaw_between(p0, p1)
        ok = abs(_wrap(est - deg)) < 1e-3
        print(f"  요청 {deg:+4d}도 -> 추정 {est:+.4f}도  {'PASS' if ok else 'FAIL'}")
        if not ok: failures.append(f"yaw{deg}")

    print("\n[2] 바닥 중심과 이동")
    p1 = transform(g, t=np.array([0.5, 0.0, -0.3])).xyz.astype(np.float64)
    d = floor_center(p1) - floor_center(p0)
    ok = np.allclose(d, [0.5, 0.0, -0.3], atol=1e-6)
    print(f"  이동량 {d.round(6)}  {'PASS' if ok else 'FAIL'}")
    if not ok: failures.append("floor")

    print("\n[3] 배율 치수 비율")
    p1 = transform(g, s=2.0).xyz.astype(np.float64)
    ratio = dims(p1) / dims(p0)
    ok = np.allclose(ratio, 2.0, atol=1e-6)
    print(f"  비율 {ratio.round(6)}  {'PASS' if ok else 'FAIL'}")
    if not ok: failures.append("scale")

    print("\n[4] 회전 부호: rot_y(+90) 은 위에서 볼 때 반시계 (-Z -> -X)")
    # 카메라는 +Z 쪽(z=+3.3)에서 방을 본다. 위에서 내려다보면 화면 위가 -Z, 오른쪽이 +X.
    # rot_y(+90): -Z 방향 -> -X 방향 = 화면 위 -> 왼쪽 = 반시계. 프롬프트 규약(반시계 +)과 일치.
    front = np.array([[0.0, 0.0, -1.0]])
    after = (rot_y(90) @ front.T).T[0]
    ok = after[0] < -0.99
    print(f"  (0,0,-1) -> {after.round(3)}  {'PASS' if ok else 'FAIL'}"
          "  (11/18 렌더에서도 -90 이 시계 방향으로 확인)")
    if not ok: failures.append("yaw_sign")

    print("\n" + "=" * 62)
    print(f"FAIL: {failures}" if failures else "ALL PASS — measure.py 정상")
    print("=" * 62)
    return not failures


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        raise SystemExit(0 if selftest() else 1)
    print(__doc__)
