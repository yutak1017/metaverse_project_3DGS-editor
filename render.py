"""
render.py — gsplat으로 3DGS 장면을 이미지로 렌더링한다.

메타버스컴퓨팅 기말 프로젝트 / 0단계 관문용

이 파일의 목표
--------------
실제 .ply 하나를 불러와 원본 → 이동 → 90도 회전 → 복원 결과를
이미지 4장으로 저장한다. 이게 되면 0단계가 끝난다.

사용법
------
    python render.py gate sample.ply --height 0.9
        -> gate_0_original.png / gate_1_moved.png
           gate_2_rotated.png  / gate_3_restored.png

    python render.py one sample.ply --out view.png
        -> 한 장만 렌더링 (설치 확인용)

    python render.py selftest
        -> GPU 없이 카메라 수학과 텐서 변환만 검증

좌표 규약 (프로젝트 전체 공통)
------------------------------
    +X = 오른쪽,  +Y = 위,  -Z = 앞
    이동 단위 = 미터, 회전 = 도(y축), 크기 = 배율
    카메라는 OpenCV 규약: 광축 +Z, x 오른쪽, y 아래
"""

from __future__ import annotations

import sys

import numpy as np

import gs_ops
from gs_ops import Gaussians, load_ply, normalize_asset, rot_y, sanitize, transform

# SH l=0 기저 상수. RGB = 0.5 + C0 * f_dc
SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# .ply 저장 형식 -> 렌더러가 먹는 형식
# ---------------------------------------------------------------------------
def to_render_tensors(g: Gaussians):
    """저장된 값을 렌더러가 기대하는 실제 값으로 변환.

    .ply는 scale을 log로, opacity를 logit으로 저장한다. 그대로 넘기면
    객체가 터무니없이 작거나 투명하게 나온다. 첫 렌더링이 새까맣게
    나오는 흔한 원인이 이것이다.
    """
    means = g.xyz.astype(np.float32)

    quats = g.rot.astype(np.float64)
    norm = np.linalg.norm(quats, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    quats = (quats / norm).astype(np.float32)          # wxyz, 정규화

    scales = np.exp(g.scale.astype(np.float64)).astype(np.float32)        # log -> 실제
    opacities = (1.0 / (1.0 + np.exp(-g.opacity.astype(np.float64))))     # logit -> 0~1
    opacities = opacities.reshape(-1).astype(np.float32)

    rgb = 0.5 + SH_C0 * g.f_dc.astype(np.float64)      # SH l=0 -> RGB
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    return means, quats, scales, opacities, rgb


def to_render_tensors_gpu(g: Gaussians, device):
    """to_render_tensors 와 같은 변환을 GPU 에서 한다 (11/18 측정: CPU 쪽이 프레임의 절반).

    올리는 데이터 양은 CPU 방식과 같다 (가우시안당 float 14개). 계산 위치만 바뀐다.
    CPU 방식은 float64 로 계산하고 이쪽은 float32 라 마지막 자리 차이가 날 수 있다.
    """
    import torch
    up = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
    means = up(g.xyz)
    q = up(g.rot)
    n = q.norm(dim=1, keepdim=True)
    quats = q / torch.where(n == 0, torch.ones_like(n), n)       # wxyz, 정규화
    scales = torch.exp(up(g.scale))                               # log -> 실제
    opacities = torch.sigmoid(up(g.opacity)).reshape(-1)          # logit -> 0~1
    rgb = (0.5 + SH_C0 * up(g.f_dc)).clamp(0.0, 1.0)              # SH l=0 -> RGB
    return means, quats, scales, opacities, rgb


# ---------------------------------------------------------------------------
# 카메라
# ---------------------------------------------------------------------------
def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """world-to-camera 4x4 행렬 (OpenCV 규약: +Z가 광축, +Y가 아래).

    eye에서 target을 바라보는 카메라.
    """
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = np.asarray(up, dtype=np.float64).reshape(3)

    fwd = target - eye
    n = np.linalg.norm(fwd)
    if n < 1e-12:
        raise ValueError("eye와 target이 같은 위치다")
    fwd /= n

    right = np.cross(fwd, up)
    n = np.linalg.norm(right)
    if n < 1e-9:
        # 위에서 똑바로 내려다보는 경우 up이 광축과 평행해진다
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, up)
        n = np.linalg.norm(right)
    right /= n

    down = np.cross(fwd, right)      # OpenCV의 +Y는 아래쪽

    # 카메라 축을 행으로 쌓으면 world->camera 회전이 된다
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ eye

    view = np.eye(4, dtype=np.float64)
    view[:3, :3] = R
    view[:3, 3] = t
    return view.astype(np.float32)


def intrinsics(fov_y_deg: float, width: int, height: int) -> np.ndarray:
    """수직 화각으로부터 3x3 내부 파라미터."""
    f = (height / 2.0) / np.tan(np.radians(fov_y_deg) / 2.0)
    return np.array(
        [[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def orbit_eye(center, radius: float, azim_deg: float, elev_deg: float) -> np.ndarray:
    """center를 중심으로 궤도 위의 카메라 위치. 데모 영상 궤적에도 쓴다."""
    c = np.asarray(center, dtype=np.float64).reshape(3)
    a, e = np.radians(azim_deg), np.radians(elev_deg)
    return c + radius * np.array(
        [np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]
    )


def frame_scene(g: Gaussians, azim_deg=35.0, elev_deg=18.0, margin=1.7):
    """장면 전체가 화면에 들어오는 카메라 위치와 타깃을 자동으로 잡는다."""
    lo, hi = gs_ops.robust_aabb(g)
    center = (lo + hi) / 2.0
    radius = float(np.linalg.norm(hi - lo)) * margin * 0.5
    radius = max(radius, 0.5)
    return orbit_eye(center, radius, azim_deg, elev_deg), center


# ---------------------------------------------------------------------------
# 렌더링 (GPU 필요)
# ---------------------------------------------------------------------------
def render(
    g: Gaussians,
    eye=None,
    target=None,
    width: int = 900,
    height: int = 700,
    fov_y_deg: float = 45.0,
    background=(1.0, 1.0, 1.0),
    prep: str = "gpu",
) -> np.ndarray:
    """장면을 렌더링해 (H, W, 3) uint8 이미지를 반환.

    prep="gpu": 전처리(exp·sigmoid·색 변환)를 GPU 에서 (기본값, 11/18 이후)
    prep="cpu": 예전 방식, numpy 로 CPU 에서 (비교 측정용)
    """
    try:
        import torch
        from gsplat import rasterization
    except ImportError as e:
        raise RuntimeError(
            "gsplat 또는 torch가 없다. Colab에서 `!pip install -q gsplat` 먼저."
        ) from e

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU가 없다. Colab에서 런타임 -> 런타임 유형 변경 -> T4 GPU."
        )

    if eye is None or target is None:
        auto_eye, auto_target = frame_scene(g)
        eye = auto_eye if eye is None else eye
        target = auto_target if target is None else target

    dev = torch.device("cuda")
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)

    if prep == "gpu":
        means, quats, scales, opacities, rgb = to_render_tensors_gpu(g, dev)
    elif prep == "cpu":
        means, quats, scales, opacities, rgb = (t(a) for a in to_render_tensors(g))
    else:
        raise ValueError("prep 는 'gpu' 또는 'cpu'")

    viewmat = t(look_at(eye, target)[None])        # (1, 4, 4)
    K = t(intrinsics(fov_y_deg, width, height)[None])  # (1, 3, 3)

    # backgrounds 인자는 gsplat 버전마다 기대하는 형태가 달라서 쓰지 않는다.
    # 대신 반환된 알파로 직접 합성한다 — 버전에 흔들리지 않는다.
    colors, alphas, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=rgb,
        viewmats=viewmat,
        Ks=K,
        width=width,
        height=height,
    )

    col = colors.detach()
    alp = alphas.detach()
    # 앞쪽 배치/카메라 축을 벗겨 (H, W, C) 형태로 맞춘다
    while col.dim() > 3:
        col = col[0]
    while alp.dim() > 3:
        alp = alp[0]
    if alp.dim() == 2:
        alp = alp.unsqueeze(-1)

    bg = torch.tensor(background, dtype=col.dtype, device=col.device).view(1, 1, 3)
    img = col + (1.0 - alp) * bg

    img = img.clamp(0.0, 1.0).cpu().numpy()
    return (img * 255.0 + 0.5).astype(np.uint8)


def save_png(img: np.ndarray, path: str) -> None:
    try:
        from PIL import Image
    except ImportError as e:
        raise RuntimeError("Pillow가 없다: pip install pillow") from e
    Image.fromarray(img).save(path)
    print(f"  저장: {path}  ({img.shape[1]}x{img.shape[0]})")


# ---------------------------------------------------------------------------
# 0단계 관문
# ---------------------------------------------------------------------------
def gate(path: str, target_height_m: float = 0.9, up_axis: str = "-y",
         width=900, height=700) -> None:
    """원본 -> 이동 -> 90도 회전 -> 복원 이미지 4장.

    네 장 모두 카메라를 고정해서 찍는다. 그래야 물체가 실제로 움직였는지
    카메라가 움직인 건지 구분이 된다.
    """
    print(f"불러오는 중: {path}")
    g = sanitize(load_ply(path))
    print(f"  가우시안 {g.count:,}개 / SH degree {g.sh_degree}")

    base = normalize_asset(g, target_height_m=target_height_m, up_axis=up_axis)
    print(f"  up_axis={up_axis} 로 세움")
    w, h, d = gs_ops.asset_dims(base)
    print(f"  정규화 후 {w:.3f} x {h:.3f} x {d:.3f} m")

    # 네 상태 모두를 담을 수 있게 넉넉히 잡은 고정 카메라
    lo, hi = gs_ops.robust_aabb(base)
    center = np.array([0.6, (lo[1] + hi[1]) / 2.0, 0.0])
    radius = max(float(np.linalg.norm(hi - lo)) * 2.2, 2.2)
    eye = orbit_eye(center, radius, azim_deg=35.0, elev_deg=18.0)

    moved = transform(base, t=[1.2, 0.0, 0.0])            # +X로 1.2m
    rotated = transform(moved, R=rot_y(90.0))             # y축 90도
    restored = transform(rotated, R=rot_y(-90.0), t=[-1.2, 0.0, 0.0])

    steps = [
        ("gate_0_original.png", base, "원본"),
        ("gate_1_moved.png", moved, "+X로 1.2m 이동"),
        ("gate_2_rotated.png", rotated, "y축 90도 회전"),
        ("gate_3_restored.png", restored, "원위치 복원"),
    ]
    for fname, scene, label in steps:
        print(f"\n[{label}]")
        lo_s, hi_s = gs_ops.robust_aabb(scene)
        print(f"  위치 범위 x: {lo_s[0]:+.3f} ~ {hi_s[0]:+.3f}")
        img = render(scene, eye=eye, target=center, width=width, height=height)
        # 새까맣거나 텅 빈 그림을 눈으로 열어보기 전에 숫자로 먼저 잡는다
        ink = float((img.astype(np.float32).std(axis=2) > 2).mean())
        print(f"  픽셀 밝기 {img.min()}~{img.max()} / 물체가 덮은 비율 약 {ink*100:.1f}%")
        if ink < 0.001:
            print("  ** 화면이 거의 비었다 — 카메라나 스케일 확인 필요")
        save_png(img, fname)

    # 복원이 원본과 수치적으로 일치하는지도 같이 본다
    err = float(np.abs(restored.xyz - base.xyz).max())
    print(f"\n복원 오차 (원본 대비 최대 좌표 차이): {err:.3e} m")
    print("4장 모두 저장되면 0단계 통과." if err < 1e-4 else "복원 오차가 크다 — 확인 필요")


# ---------------------------------------------------------------------------
# GPU 없이 되는 검증
# ---------------------------------------------------------------------------
def selftest() -> bool:
    print("=" * 62)
    print("render selftest (GPU 불필요 — 카메라 수학과 텐서 변환만)")
    print("=" * 62)
    failures = []

    # --- 1. look_at: 타깃이 화면 중앙에 맺히는가 -----------------------
    print("\n[1] look_at + intrinsics: 타깃이 화면 중앙에 오는가")
    W, H = 800, 600
    eye, target = np.array([2.0, 1.5, 3.0]), np.array([0.0, 0.5, 0.0])
    V, K = look_at(eye, target), intrinsics(45.0, W, H)
    p_cam = V[:3, :3] @ target + V[:3, 3]
    uv = K @ p_cam
    u, v = uv[0] / uv[2], uv[1] / uv[2]
    print(f"  타깃 투영 위치 ({u:.2f}, {v:.2f}) / 화면 중앙 ({W/2:.1f}, {H/2:.1f})")
    print(f"  카메라 좌표계 깊이 z = {p_cam[2]:.3f} (양수여야 앞에 있음)")
    if abs(u - W / 2) < 1e-3 and abs(v - H / 2) < 1e-3 and p_cam[2] > 0:
        print("  -> PASS")
    else:
        failures.append("look_at_center")

    # --- 2. 위/오른쪽이 화면에서 위/오른쪽인가 -------------------------
    print("\n[2] 좌표 방향: +Y는 화면 위, +X는 화면 오른쪽")
    eye2, tgt2 = np.array([0.0, 0.0, 4.0]), np.zeros(3)
    V2 = look_at(eye2, tgt2)
    K2 = intrinsics(45.0, W, H)

    def project(p):
        pc = V2[:3, :3] @ np.asarray(p, float) + V2[:3, 3]
        q = K2 @ pc
        return q[0] / q[2], q[1] / q[2]

    u_c, v_c = project([0, 0, 0])
    u_up, v_up = project([0, 1, 0])
    u_r, v_r = project([1, 0, 0])
    print(f"  원점      -> ({u_c:7.1f}, {v_c:7.1f})")
    print(f"  +Y 1m     -> ({u_up:7.1f}, {v_up:7.1f})   v가 더 작아야 '위'")
    print(f"  +X 1m     -> ({u_r:7.1f}, {v_r:7.1f})   u가 더 커야 '오른쪽'")
    if v_up < v_c - 1.0 and u_r > u_c + 1.0:
        print("  -> PASS")
    else:
        failures.append("axis_direction")

    # --- 3. 저장 형식 -> 렌더 형식 변환 --------------------------------
    print("\n[3] log/logit -> 실제값 변환")
    g = gs_ops.make_synthetic(200, deg=0)
    g.scale[:] = np.log(0.02)        # 2cm 가우시안
    g.opacity[:] = 0.0               # logit 0 -> 불투명도 0.5
    g.f_dc[:] = 0.0                  # -> 회색 0.5
    means, quats, scales, opac, rgb = to_render_tensors(g)
    qn = np.linalg.norm(quats, axis=1)
    print(f"  scale  {scales.min():.4f} ~ {scales.max():.4f}  (기대 0.02)")
    print(f"  opacity {opac.min():.4f} ~ {opac.max():.4f}  (기대 0.5)")
    print(f"  rgb     {rgb.min():.4f} ~ {rgb.max():.4f}  (기대 0.5)")
    print(f"  쿼터니언 노름 {qn.min():.6f} ~ {qn.max():.6f}  (기대 1.0)")
    ok3 = (
        np.allclose(scales, 0.02, atol=1e-6)
        and np.allclose(opac, 0.5, atol=1e-6)
        and np.allclose(rgb, 0.5, atol=1e-6)
        and np.allclose(qn, 1.0, atol=1e-5)
    )
    print("  -> PASS" if ok3 else "  -> FAIL")
    if not ok3:
        failures.append("tensor_conversion")

    # --- 4. 궤도 카메라 --------------------------------------------------
    print("\n[4] orbit_eye: 반지름과 높이")
    c = np.array([1.0, 0.5, -2.0])
    for az in (0.0, 90.0, 180.0):
        e = orbit_eye(c, 3.0, az, 0.0)
        r = np.linalg.norm(e - c)
        print(f"  방위각 {az:5.1f}도 -> 거리 {r:.4f} (기대 3.0)")
        if abs(r - 3.0) > 1e-6:
            failures.append("orbit")
    e_up = orbit_eye(c, 3.0, 0.0, 90.0)
    print(f"  고도각 90도 -> y = {e_up[1]:.4f} (기대 {c[1]+3.0:.4f})")
    if abs(e_up[1] - (c[1] + 3.0)) > 1e-6:
        failures.append("orbit_elev")
    if not any(f.startswith("orbit") for f in failures):
        print("  -> PASS")

    # --- 5. 위에서 내려다보기 (up 벡터 특이점) --------------------------
    print("\n[5] 바로 위에서 내려다보는 카메라 (특이점 처리)")
    try:
        V5 = look_at([0, 5, 0], [0, 0, 0])
        R5 = V5[:3, :3]
        orth = np.abs(R5 @ R5.T - np.eye(3)).max()
        det = float(np.linalg.det(R5))
        print(f"  직교성 오차 {orth:.3e} / 행렬식 {det:.6f} (기대 1.0)")
        if orth < 1e-9 and abs(det - 1.0) < 1e-9:
            print("  -> PASS")
        else:
            failures.append("topdown")
    except Exception as exc:
        print(f"  예외 발생: {exc}")
        failures.append("topdown")

    print("\n" + "=" * 62)
    if failures:
        print(f"FAIL — {failures}")
    else:
        print("ALL PASS  (렌더링 자체는 GPU에서 확인해야 함)")
    print("=" * 62)
    return not failures


# ---------------------------------------------------------------------------
def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    cmd = argv[1]

    if cmd == "selftest":
        return 0 if selftest() else 1

    if cmd == "gate":
        if len(argv) < 3:
            print("사용법: python render.py gate <file.ply> [--height 0.9] [--up -y]")
            return 1
        h = 0.9
        if "--height" in argv:
            h = float(argv[argv.index("--height") + 1])
        up = "-y"
        if "--up" in argv:
            up = argv[argv.index("--up") + 1]
        gate(argv[2], target_height_m=h, up_axis=up)
        return 0

    if cmd == "one":
        if len(argv) < 3:
            print("사용법: python render.py one <file.ply> [--out view.png]")
            return 1
        out = "view.png"
        if "--out" in argv:
            out = argv[argv.index("--out") + 1]
        g = sanitize(load_ply(argv[2]))
        print(f"가우시안 {g.count:,}개 / SH degree {g.sh_degree}")
        save_png(render(g), out)
        return 0

    print(f"알 수 없는 명령: {cmd}")
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
