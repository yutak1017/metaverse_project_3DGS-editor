"""
gs_ops.py — 3D Gaussian Splatting .ply I/O and rigid transforms with SH rotation.

메타버스컴퓨팅 기말 프로젝트 (주제 2: LLM 기반 3DGS 공간 합성)

핵심 기능
---------
load_ply / save_ply   : INRIA 3DGS .ply 무손실 왕복
transform             : 강체 변환 + 균일 스케일 (SH 계수 회전 포함)
merge                 : 여러 에셋을 전역 좌표계로 병합
normalize_asset       : TRELLIS 등의 출력을 실측 크기/방향으로 정규화
sh_rotation_matrices  : 렌더러의 SH 기저로부터 밴드별 회전 연산자를 수치적으로 구성

.ply 속성 레이아웃 (INRIA gaussian-splatting 규약)
-------------------------------------------------
x, y, z               : 위치
nx, ny, nz            : 법선 (보통 0, 렌더링에 미사용)
f_dc_0..2             : SH l=0 (RGB 3채널)
f_rest_0..N           : SH l>=1. **채널 우선(channel-major)** 저장:
                        [ch0 coeff1..K] [ch1 coeff1..K] [ch2 coeff1..K]
                        K = (deg+1)^2 - 1  (deg=3 -> K=15, N=44)
opacity               : logit (sigmoid 적용 전)
scale_0..2            : log 스케일 (exp 적용 전)
rot_0..3              : 쿼터니언 **wxyz 순서** (rot_0 = 실수부)

사용 예
-------
    python gs_ops.py selftest
    python gs_ops.py roundtrip asset.ply
    python gs_ops.py info asset.ply
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace

import numpy as np
from plyfile import PlyData, PlyElement

# ---------------------------------------------------------------------------
# SH 기저 상수 — INRIA 3DGS의 eval_sh()와 정확히 일치해야 한다.
# 하나라도 틀리면 회전 결과가 조용히 잘못된다.
# ---------------------------------------------------------------------------
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)

# 밴드 l의 계수는 전체 인덱스 l^2 .. (l+1)^2-1 을 차지한다.
BAND_SLICES = {0: slice(0, 1), 1: slice(1, 4), 2: slice(4, 9), 3: slice(9, 16)}


@dataclass
class Gaussians:
    """3DGS 장면 하나. 모든 배열의 첫 축은 가우시안 개수 N."""

    xyz: np.ndarray        # (N, 3) float32
    normals: np.ndarray    # (N, 3) float32
    f_dc: np.ndarray       # (N, 3) float32          — SH l=0, 채널별
    f_rest: np.ndarray     # (N, 3, K) float32       — SH l>=1, [채널, 계수]
    opacity: np.ndarray    # (N, 1) float32
    scale: np.ndarray      # (N, 3) float32          — log
    rot: np.ndarray        # (N, 4) float32          — wxyz

    @property
    def count(self) -> int:
        return self.xyz.shape[0]

    @property
    def sh_degree(self) -> int:
        k = self.f_rest.shape[2]
        return int(round(np.sqrt(k + 1))) - 1

    def copy(self) -> "Gaussians":
        return Gaussians(
            xyz=self.xyz.copy(),
            normals=self.normals.copy(),
            f_dc=self.f_dc.copy(),
            f_rest=self.f_rest.copy(),
            opacity=self.opacity.copy(),
            scale=self.scale.copy(),
            rot=self.rot.copy(),
        )


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_ply(path: str) -> Gaussians:
    """INRIA 3DGS .ply를 읽는다. f_rest 개수로 SH 차수를 자동 판별."""
    ply = PlyData.read(path)
    v = ply["vertex"]
    names = {p.name for p in v.properties}

    def col(name: str) -> np.ndarray:
        return np.asarray(v[name], dtype=np.float32)

    n_rest = sum(1 for nm in names if nm.startswith("f_rest_"))
    if n_rest % 3 != 0:
        raise ValueError(f"f_rest 개수가 3의 배수가 아님: {n_rest}")
    k = n_rest // 3  # 채널당 계수 개수

    xyz = np.stack([col("x"), col("y"), col("z")], axis=1)

    if {"nx", "ny", "nz"} <= names:
        normals = np.stack([col("nx"), col("ny"), col("nz")], axis=1)
    else:
        normals = np.zeros_like(xyz)

    f_dc = np.stack([col(f"f_dc_{i}") for i in range(3)], axis=1)

    # 채널 우선 저장을 (N, 3, K)로 복원.
    # SH degree 0 (f_rest 없음)도 유효한 3DGS 파일이다 — TRELLIS 출력이 그렇다.
    if n_rest:
        f_rest = np.stack([col(f"f_rest_{i}") for i in range(n_rest)], axis=1)
        f_rest = f_rest.reshape(-1, 3, k)
    else:
        f_rest = np.zeros((xyz.shape[0], 3, 0), dtype=np.float32)

    opacity = col("opacity").reshape(-1, 1)
    scale = np.stack([col(f"scale_{i}") for i in range(3)], axis=1)
    rot = np.stack([col(f"rot_{i}") for i in range(4)], axis=1)

    return Gaussians(xyz, normals, f_dc, f_rest, opacity, scale, rot)


def _attribute_names(k: int) -> list[str]:
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(3 * k)]
    names += ["opacity"]
    names += [f"scale_{i}" for i in range(3)]
    names += [f"rot_{i}" for i in range(4)]
    return names


def save_ply(path: str, g: Gaussians) -> None:
    """INRIA 규약 그대로 저장. 속성 순서와 float32를 보존한다."""
    k = g.f_rest.shape[2]
    cols = [
        g.xyz,
        g.normals,
        g.f_dc,
        g.f_rest.reshape(g.count, 3 * k),  # (N,3,K) -> 채널 우선 평탄화
        g.opacity,
        g.scale,
        g.rot,
    ]
    flat = np.concatenate([c.astype(np.float32, copy=False) for c in cols], axis=1)

    names = _attribute_names(k)
    assert flat.shape[1] == len(names), (flat.shape, len(names))

    dtype = [(nm, "f4") for nm in names]
    arr = np.empty(g.count, dtype=dtype)
    for i, nm in enumerate(names):
        arr[nm] = flat[:, i]

    PlyData([PlyElement.describe(arr, "vertex")]).write(path)


# ---------------------------------------------------------------------------
# SH 회전
# ---------------------------------------------------------------------------
def sh_basis(dirs: np.ndarray, deg: int) -> np.ndarray:
    """정규화된 방향 (M,3)에 대해 SH 기저값 (M, (deg+1)^2)를 반환.

    INRIA eval_sh()의 부호/상수 규약을 그대로 따른다.
    """
    d = np.asarray(dirs, dtype=np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]

    out = [np.full_like(x, C0)]
    if deg > 0:
        out += [-C1 * y, C1 * z, -C1 * x]
    if deg > 1:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        out += [
            C2[0] * xy,
            C2[1] * yz,
            C2[2] * (2.0 * zz - xx - yy),
            C2[3] * xz,
            C2[4] * (xx - yy),
        ]
    if deg > 2:
        out += [
            C3[0] * y * (3.0 * xx - yy),
            C3[1] * xy * z,
            C3[2] * y * (4.0 * zz - xx - yy),
            C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            C3[4] * x * (4.0 * zz - xx - yy),
            C3[5] * z * (xx - yy),
            C3[6] * x * (xx - 3.0 * yy),
        ]
    return np.stack(out, axis=1)


def _fibonacci_sphere(m: int) -> np.ndarray:
    i = np.arange(m, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / m)
    golden = np.pi * (1.0 + 5.0**0.5)
    theta = golden * i
    return np.stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)],
        axis=1,
    )


def sh_rotation_matrices(R: np.ndarray, deg: int, n_samples: int = 256) -> dict:
    """회전 R에 대한 밴드별 SH 회전 연산자 {l: (n_l, n_l)}를 수치적으로 구성.

    왜 수치적으로 하는가
    --------------------
    Wigner-D 행렬을 해석적으로 구현하면 실수형 SH의 부호/정규화 규약이
    렌더러와 어긋나기 쉽고, 어긋나도 조용히 틀린 결과가 나온다. 여기서는
    렌더러 자신의 기저(sh_basis)를 샘플링해 최소제곱으로 연산자를 구하므로
    규약 불일치가 원리적으로 발생하지 않는다. 회전당 한 번만 계산해서
    해당 객체의 모든 가우시안에 재사용하므로 비용도 무시할 수준이다.

    유도
    ----
    회전된 장면이 올바르게 보이려면 f'(d) = f(R^T d), 즉 f'(R d) = f(d) 여야 한다.
    Y_i(R^T d) = sum_j M_ji Y_j(d) 로 두면 c' = M c 가 된다.

    방향 샘플 d_m 에 대해 A[m,j] = Y_j(d_m), B[m,i] = Y_i(R^T d_m) 이라 하고
    lstsq(A, B) = X 를 풀면 B = A X, 즉
        Y_i(R^T d_m) = sum_j Y_j(d_m) X[j,i]
    이므로 M[j,i] = X[j,i] 이다. **X를 전치하지 않고 그대로 쓴다.**
    (전치하면 M(R^T)를 얻게 되어 반대 방향으로 회전한다. y축 회전끼리는
     가환이므로 합성 테스트로는 이 실수가 잡히지 않는다 — selftest [5]는
     반드시 비가환 회전을 쓸 것.)
    """
    R = np.asarray(R, dtype=np.float64)
    dirs = _fibonacci_sphere(n_samples)
    A = sh_basis(dirs, deg)                 # (M, K);  A[m,j] = Y_j(d_m)
    B = sh_basis(dirs @ R, deg)             # (M, K);  dirs @ R 의 각 행 = R^T d_m

    mats = {}
    for l in range(deg + 1):
        sl = BAND_SLICES[l]
        x, *_ = np.linalg.lstsq(A[:, sl], B[:, sl], rcond=None)
        mats[l] = x
    return mats


def rotate_sh(f_dc: np.ndarray, f_rest: np.ndarray, R: np.ndarray):
    """SH 계수를 회전. f_dc (N,3), f_rest (N,3,K) -> 같은 형상.

    l=0 (DC)은 회전 불변이므로 그대로 통과시킨다.
    """
    k = f_rest.shape[2]
    deg = int(round(np.sqrt(k + 1))) - 1
    if deg < 1:
        return f_dc.copy(), f_rest.copy()

    mats = sh_rotation_matrices(R, deg)
    out = np.empty_like(f_rest, dtype=np.float64)
    src = f_rest.astype(np.float64)

    for l in range(1, deg + 1):
        # 전체 인덱스 l^2..(l+1)^2-1  ->  f_rest 인덱스는 1만큼 당겨짐
        lo = l * l - 1
        hi = (l + 1) * (l + 1) - 1
        # (N,3,n_l) @ (n_l,n_l)^T  ->  계수축에 M 적용
        out[:, :, lo:hi] = src[:, :, lo:hi] @ mats[l].T

    return f_dc.copy(), out.astype(np.float32)


# ---------------------------------------------------------------------------
# 쿼터니언 (wxyz)
# ---------------------------------------------------------------------------
def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """해밀턴 곱 a ⊗ b. 입력 (...,4) wxyz."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """회전행렬 -> 쿼터니언 (wxyz). Shepperd 방식으로 수치 안정성 확보."""
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def rot_y(deg: float) -> np.ndarray:
    """y축 회전행렬. 가구 배치는 이것만 쓰면 충분하다."""
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 변환 / 병합
# ---------------------------------------------------------------------------
def transform(
    g: Gaussians,
    R: np.ndarray | None = None,
    t: np.ndarray | None = None,
    s: float = 1.0,
) -> Gaussians:
    """p' = R (s p) + t 를 적용한 새 Gaussians를 반환. 원본은 보존.

    적용 내역
    ---------
    위치    : R (s p) + t
    회전    : q' = q_R ⊗ q
    스케일  : log_scale' = log_scale + log(s)    (균일 스케일만)
    SH      : 밴드별 회전 (l=0 제외)
    불투명도: 불변

    균일 스케일만 지원하는 이유: 비균일 스케일은 가우시안 공분산을
    (쿼터니언 + 축별 스케일) 형태로 더 이상 표현할 수 없게 만든다.
    """
    if s <= 0:
        raise ValueError(f"스케일은 양수여야 함: {s}")

    out = g.copy()

    # 위치
    xyz = out.xyz.astype(np.float64) * s
    if R is not None:
        xyz = xyz @ np.asarray(R, dtype=np.float64).T
    if t is not None:
        xyz = xyz + np.asarray(t, dtype=np.float64).reshape(1, 3)
    out.xyz = xyz.astype(np.float32)

    # 로그 스케일
    if s != 1.0:
        out.scale = (out.scale.astype(np.float64) + np.log(s)).astype(np.float32)

    if R is not None:
        R64 = np.asarray(R, dtype=np.float64)

        # 가우시안 자체 회전
        qR = quat_from_matrix(R64)[None, :]
        q = out.rot.astype(np.float64)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        out.rot = quat_multiply(qR, q).astype(np.float32)

        # SH 계수 회전 — 이걸 빼먹으면 뷰 의존 반사광이 원래 방향에 붙어 있다
        out.f_dc, out.f_rest = rotate_sh(out.f_dc, out.f_rest, R64)

        # 법선도 같이 돌려둔다 (렌더링에는 안 쓰이지만 일관성 유지)
        out.normals = (out.normals.astype(np.float64) @ R64.T).astype(np.float32)

    return out


def sanitize(g: Gaussians, opacity_clip: float = 20.0, verbose: bool = True) -> Gaussians:
    """비정상 값을 정리한 새 Gaussians를 반환.

    왜 필요한가
    -----------
    TRELLIS 출력에는 opacity(logit)가 +inf인 가우시안이 소수 섞여 나온다.
    sigmoid(inf)=1 이라 "완전 불투명"이라는 뜻이고 렌더링 자체는 대개 되지만,
    평균/정렬/손실 계산 같은 후속 연산에서 inf가 NaN을 만들어 장면 전체를
    날려버릴 수 있다. logit 20이면 sigmoid가 사실상 1(1-2e-9)이므로
    클리핑해도 보이는 결과는 같다.

    위치/스케일/회전이 비유한값인 가우시안은 복구할 수 없으므로 제거한다.
    """
    out = g.copy()

    n_clip = int((~np.isfinite(out.opacity)).sum())
    out.opacity = np.nan_to_num(
        out.opacity, nan=0.0, posinf=opacity_clip, neginf=-opacity_clip
    ).astype(np.float32)
    out.opacity = np.clip(out.opacity, -opacity_clip, opacity_clip)

    keep = (
        np.isfinite(out.xyz).all(axis=1)
        & np.isfinite(out.scale).all(axis=1)
        & np.isfinite(out.rot).all(axis=1)
        & np.isfinite(out.f_dc).all(axis=1)
    )
    if out.f_rest.shape[2]:
        keep &= np.isfinite(out.f_rest).all(axis=(1, 2))

    n_drop = int((~keep).sum())
    if n_drop:
        out = Gaussians(
            xyz=out.xyz[keep], normals=out.normals[keep], f_dc=out.f_dc[keep],
            f_rest=out.f_rest[keep], opacity=out.opacity[keep],
            scale=out.scale[keep], rot=out.rot[keep],
        )

    if verbose and (n_clip or n_drop):
        print(f"  [sanitize] opacity 클립 {n_clip}개 / 가우시안 제거 {n_drop}개")
    return out


SH_C0 = 0.28209479177387814          # render.py 와 같은 값 (SH l=0 기저)
_LUMA = np.array([0.299, 0.587, 0.114])


def tint(g: Gaussians, rgb255, keep_shading: bool = True) -> Gaussians:
    """객체 전체의 색을 바꾼다. 원본은 그대로 두고 새 Gaussians 를 돌려준다.

    keep_shading=True: 원래의 밝기 차이(그늘·무늬)는 살리고 색조만 바꾼다.
        각 가우시안의 밝기 / 객체 밝기 중앙값 = 비율 k 를 목표색에 곱한다.
        그래서 '평균적인' 부분이 목표색이 되고, 어두운 곳은 어둡게 남는다.
    keep_shading=False: 전부 같은 색 (실루엣처럼 보인다).
    보는 방향에 따른 색(f_rest)은 원래 색의 일부이므로 0 으로 지운다.
    """
    target = np.clip(np.asarray(rgb255, dtype=np.float64) / 255.0, 0.0, 1.0)
    out = g.copy()
    if keep_shading:
        base = np.clip(0.5 + SH_C0 * g.f_dc.astype(np.float64), 0.0, 1.0)
        lum = base @ _LUMA
        ref = float(np.median(lum))
        k = np.clip(lum / max(ref, 1e-6), 0.0, 2.0)[:, None]
        new = np.clip(target[None, :] * k, 0.0, 1.0)
    else:
        new = np.broadcast_to(target, g.f_dc.shape)
    out.f_dc = ((new - 0.5) / SH_C0).astype(np.float32)
    out.f_rest = np.zeros_like(g.f_rest)
    return out


def room_shell(width: float, depth: float, height: float = 2.6, spacing: float = 0.04,
               walls=("floor", "back", "left", "right"), sh_k: int = 0,
               tile: float = 0.5) -> Gaussians:
    """방의 바닥과 벽을 납작한 가우시안 격자로 만든다.

    좌표: 바닥 중앙이 원점, +X 오른쪽, +Z 앞(카메라 쪽), +Y 위.
    카메라 쪽 앞벽과 천장은 만들지 않는다 (세우면 방 안이 가려진다).
    sh_k: f_rest 계수 개수. merge 는 SH 차수가 섞이면 거부하므로 에셋과 맞춘다.
    조명이 없는 렌더라 단색이면 깊이감이 없다 -> 바닥은 tile 간격 체크무늬,
    벽은 아래쪽이 약간 어두운 세로 그라데이션.
    """
    sp = float(spacing)
    thin = 0.002                         # 법선 방향 두께 (m)
    eps = 0.005                          # 물체 바닥·벽면과 겹쳐 깜빡이지 않게 살짝 바깥
    hw, hd, h = width / 2.0, depth / 2.0, float(height)
    ax = lambda lo, hi: np.arange(lo + sp / 2, hi, sp)
    parts = []                           # (xyz, rgb, log_scale)

    if "floor" in walls:
        X, Z = np.meshgrid(ax(-hw, hw), ax(-hd, hd), indexing="ij")
        X, Z = X.ravel(), Z.ravel()
        xyz = np.stack([X, np.full_like(X, -eps), Z], 1)
        checker = (np.floor(X / tile) + np.floor(Z / tile)) % 2
        shade = np.where(checker == 0, 1.0, 0.93)[:, None]
        rgb = np.array([0.80, 0.76, 0.70]) * shade
        sc = np.log([sp * 0.6, thin, sp * 0.6])
        parts.append((xyz, rgb, np.tile(sc, (len(X), 1))))

    def wall(fixed_axis, fixed_val, u, v, base):
        U, V = np.meshgrid(u, v, indexing="ij")
        U, V = U.ravel(), V.ravel()                 # V 는 항상 높이(y)
        xyz = np.zeros((len(U), 3))
        xyz[:, 1] = V
        if fixed_axis == "z":
            xyz[:, 0], xyz[:, 2] = U, fixed_val
            sc = np.log([sp * 0.6, sp * 0.6, thin])
        else:
            xyz[:, 2], xyz[:, 0] = U, fixed_val
            sc = np.log([thin, sp * 0.6, sp * 0.6])
        shade = (0.86 + 0.14 * (V / h))[:, None]
        parts.append((xyz, np.array(base) * shade, np.tile(sc, (len(U), 1))))

    if "back" in walls:
        wall("z", -hd - eps, ax(-hw, hw), ax(0.0, h), [0.93, 0.92, 0.89])
    if "left" in walls:
        wall("x", -hw - eps, ax(-hd, hd), ax(0.0, h), [0.88, 0.87, 0.84])
    if "right" in walls:
        wall("x", hw + eps, ax(-hd, hd), ax(0.0, h), [0.88, 0.87, 0.84])

    xyz = np.concatenate([p[0] for p in parts]).astype(np.float32)
    rgb = np.clip(np.concatenate([p[1] for p in parts]), 0.0, 1.0)
    n = xyz.shape[0]
    return Gaussians(
        xyz=xyz,
        normals=np.zeros((n, 3), np.float32),
        f_dc=((rgb - 0.5) / SH_C0).astype(np.float32),
        f_rest=np.zeros((n, 3, int(sh_k)), np.float32),
        opacity=np.full((n, 1), 5.0, np.float32),          # sigmoid(5) ~ 0.993
        scale=np.concatenate([p[2] for p in parts]).astype(np.float32),
        rot=np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (n, 1)),
    )


def merge(items: list[Gaussians]) -> Gaussians:
    """여러 Gaussians를 하나로 이어붙인다. SH 차수가 다르면 거부."""
    if not items:
        raise ValueError("병합할 항목이 없음")
    degs = {g.sh_degree for g in items}
    if len(degs) > 1:
        raise ValueError(f"SH 차수가 섞여 있음: {sorted(degs)}. 먼저 맞춰야 함.")
    return Gaussians(
        xyz=np.concatenate([g.xyz for g in items], 0),
        normals=np.concatenate([g.normals for g in items], 0),
        f_dc=np.concatenate([g.f_dc for g in items], 0),
        f_rest=np.concatenate([g.f_rest for g in items], 0),
        opacity=np.concatenate([g.opacity for g in items], 0),
        scale=np.concatenate([g.scale for g in items], 0),
        rot=np.concatenate([g.rot for g in items], 0),
    )


# ---------------------------------------------------------------------------
# 에셋 정규화
# ---------------------------------------------------------------------------
def robust_aabb(g: Gaussians, lo_pct: float = 1.0, hi_pct: float = 99.0):
    """퍼센타일 기반 AABB.

    이상치 가우시안 몇 개가 bbox를 수 미터씩 늘려놓는 일이 흔하다.
    TRELLIS 출력은 특히 떠다니는 파편이 섞여 나온다.
    """
    lo = np.percentile(g.xyz, lo_pct, axis=0)
    hi = np.percentile(g.xyz, hi_pct, axis=0)
    return lo.astype(np.float64), hi.astype(np.float64)


def normalize_asset(
    g: Gaussians,
    target_height_m: float,
    up_axis: str = "y",
    lo_pct: float = 1.0,
    hi_pct: float = 99.0,
) -> Gaussians:
    """에셋을 실측 크기/방향/접지 기준으로 정규화.

    순서가 중요하다:
      1) up-axis를 y로 교정
      2) 퍼센타일 AABB로 현재 높이 측정
      3) target_height_m 이 되도록 균일 스케일
      4) 바닥 접지 (y_min = 0)
      5) xz 중심을 원점으로

    up_axis: 입력 에셋의 up 방향 ('y' | '-y' | 'z' | '-z')
             TRELLIS 출력은 '-y' (y가 아래를 향함)
    """
    out = g
    if up_axis == "z":
        # z-up -> y-up
        out = transform(out, R=np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]))
    elif up_axis == "-z":
        out = transform(out, R=np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]))
    elif up_axis == "-y":
        # y-down -> y-up. x축 180도 회전. TRELLIS/SPZ 계열 출력이 여기 해당한다.
        out = transform(out, R=np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]))
    elif up_axis != "y":
        raise ValueError(f"up_axis는 'y' | '-y' | 'z' | '-z' 중 하나: {up_axis}")

    lo, hi = robust_aabb(out, lo_pct, hi_pct)
    height = float(hi[1] - lo[1])
    if height <= 1e-9:
        raise ValueError("높이가 0에 가까움 — AABB 계산 실패")
    s = target_height_m / height
    out = transform(out, s=s)

    lo, hi = robust_aabb(out, lo_pct, hi_pct)
    t = np.array([-(lo[0] + hi[0]) / 2.0, -lo[1], -(lo[2] + hi[2]) / 2.0])
    return transform(out, t=t)


def asset_dims(g: Gaussians, lo_pct: float = 1.0, hi_pct: float = 99.0):
    """(width, height, depth) in meters — 충돌 검사와 카탈로그 JSON에 사용."""
    lo, hi = robust_aabb(g, lo_pct, hi_pct)
    return tuple(float(v) for v in (hi - lo))


# ---------------------------------------------------------------------------
# 테스트
# ---------------------------------------------------------------------------
def make_synthetic(n: int = 500, deg: int = 3, seed: int = 0) -> Gaussians:
    """테스트용 합성 장면. 실제 .ply가 없어도 파이프라인을 검증할 수 있다."""
    rng = np.random.default_rng(seed)
    k = (deg + 1) ** 2 - 1
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return Gaussians(
        xyz=rng.normal(scale=0.5, size=(n, 3)).astype(np.float32),
        normals=np.zeros((n, 3), np.float32),
        f_dc=rng.normal(size=(n, 3)).astype(np.float32),
        f_rest=rng.normal(scale=0.3, size=(n, 3, k)).astype(np.float32),
        opacity=rng.normal(size=(n, 1)).astype(np.float32),
        scale=rng.normal(loc=-3.0, scale=0.3, size=(n, 3)).astype(np.float32),
        rot=q.astype(np.float32),
    )


def roundtrip_check(path: str, tmp: str = "_roundtrip.ply") -> bool:
    """읽고 그대로 저장한 뒤 다시 읽어 비트 단위로 같은지 확인.

    11/11 게이트. 이게 통과하지 않으면 아래 모든 단계가 무의미하다.
    """
    a = load_ply(path)
    save_ply(tmp, a)
    b = load_ply(tmp)

    ok = True
    for field in ("xyz", "normals", "f_dc", "f_rest", "opacity", "scale", "rot"):
        x, y = getattr(a, field), getattr(b, field)
        if x.shape != y.shape:
            print(f"  [FAIL] {field}: 형상 불일치 {x.shape} != {y.shape}")
            ok = False
            continue
        if not np.array_equal(x, y):
            d = np.abs(x.astype(np.float64) - y.astype(np.float64)).max()
            print(f"  [FAIL] {field}: 최대 오차 {d:.3e}")
            ok = False
        else:
            print(f"  [ ok ] {field}: {x.shape} 일치")

    print(f"  가우시안 {a.count:,}개 / SH degree {a.sh_degree}")
    return ok


def _analytic_l1_rotation(c: np.ndarray, R: np.ndarray) -> np.ndarray:
    """l=1 계수의 해석적 회전. 수치 해법을 검증하는 독립 구현.

    기저는 (-C1·y, C1·z, -C1·x) 이므로 f(d) = C1 · v·d,  v = (-c3, -c1, c2).
    f'(d) = f(R^T d) = C1 · (R v)·d  이므로 v' = R v.
    """
    v = np.array([-c[2], -c[0], c[1]], dtype=np.float64)
    vp = R @ v
    return np.array([-vp[1], vp[2], -vp[0]])


def selftest() -> bool:
    print("=" * 62)
    print("gs_ops selftest")
    print("=" * 62)
    failures = []

    # --- 1. .ply 왕복 (합성 데이터) -------------------------------------
    print("\n[1] .ply 왕복 무손실")
    g = make_synthetic(400, deg=3)
    save_ply("_syn.ply", g)
    if roundtrip_check("_syn.ply"):
        print("  -> PASS")
    else:
        failures.append("roundtrip")

    # --- 2. SH 회전: 수치 해법 vs 해석 해법 (l=1) -----------------------
    print("\n[2] SH l=1 회전: 수치 vs 해석")
    R = rot_y(37.0) @ np.array(
        [[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]]
    )
    mats = sh_rotation_matrices(R, deg=3)
    c = np.array([0.7, -0.2, 0.45])
    num = mats[1] @ c
    ana = _analytic_l1_rotation(c, R)
    err = np.abs(num - ana).max()
    print(f"  수치 {np.round(num, 6)}")
    print(f"  해석 {np.round(ana, 6)}")
    print(f"  최대 오차 {err:.3e}")
    if err < 1e-9:
        print("  -> PASS")
    else:
        failures.append("sh_l1")

    # --- 2b. 정의적 성질 f'(R d) == f(d) --------------------------------
    # 규약에 의존하지 않는 가장 강한 검증. 전치 방향 실수를 확실히 잡는다.
    print("\n[2b] 정의적 성질 f'(Rd) == f(d), 모든 밴드")
    rng = np.random.default_rng(7)
    probes = _fibonacci_sphere(64)
    worst = 0.0
    for l in (1, 2, 3):
        sl = BAND_SLICES[l]
        n_l = sl.stop - sl.start
        coef = rng.normal(size=n_l)
        coef_r = mats[l] @ coef
        f_orig = sh_basis(probes, 3)[:, sl] @ coef
        f_rot = sh_basis(probes @ R.T, 3)[:, sl] @ coef_r  # 각 행 = R d
        e = np.abs(f_rot - f_orig).max()
        worst = max(worst, e)
        print(f"  l={l}  max |f'(Rd) - f(d)| = {e:.3e}")
    if worst < 1e-10:
        print("  -> PASS")
    else:
        failures.append("sh_defining_property")

    # --- 3. SH 회전 연산자가 직교행렬인가 -------------------------------
    print("\n[3] SH 회전 연산자 직교성 (M^T M = I)")
    for l in (1, 2, 3):
        M = mats[l]
        e = np.abs(M.T @ M - np.eye(M.shape[0])).max()
        print(f"  l={l}  n={M.shape[0]}  ||M^T M - I||_inf = {e:.3e}")
        if e > 1e-8:
            failures.append(f"orthogonality_l{l}")
    if not any(f.startswith("orthogonality") for f in failures):
        print("  -> PASS")

    # --- 4. 항등 회전은 항등 연산자 -------------------------------------
    print("\n[4] 항등 회전 -> 항등 연산자")
    I = sh_rotation_matrices(np.eye(3), deg=3)
    e = max(np.abs(I[l] - np.eye(I[l].shape[0])).max() for l in (1, 2, 3))
    print(f"  최대 오차 {e:.3e}")
    if e < 1e-9:
        print("  -> PASS")
    else:
        failures.append("identity")

    # --- 5. 회전 합성: R2(R1(g)) == (R2 R1)(g) --------------------------
    # 반드시 비가환 회전을 쓸 것. y축 회전끼리는 가환이라 전치 실수가 통과한다.
    print("\n[5] 회전 합성 일관성 (비가환)")
    R1 = rot_y(25.0)
    R2 = np.array(
        [[1, 0, 0], [0, np.cos(0.7), -np.sin(0.7)], [0, np.sin(0.7), np.cos(0.7)]]
    )
    a = transform(transform(g, R=R1), R=R2)
    b = transform(g, R=R2 @ R1)
    e_xyz = np.abs(a.xyz - b.xyz).max()
    e_sh = np.abs(a.f_rest - b.f_rest).max()
    # 쿼터니언은 q와 -q가 같은 회전이므로 부호를 맞춰서 비교
    sign = np.sign(np.sum(a.rot * b.rot, axis=1, keepdims=True))
    sign[sign == 0] = 1.0
    e_rot = np.abs(a.rot * sign - b.rot).max()
    print(f"  위치 {e_xyz:.3e} / SH {e_sh:.3e} / 회전 {e_rot:.3e}")
    if max(e_xyz, e_sh, e_rot) < 1e-4:
        print("  -> PASS")
    else:
        failures.append("composition")

    # --- 6. 왕복 회전은 원본 복원 ---------------------------------------
    print("\n[6] R 적용 후 R^T 적용 -> 원본 복원")
    back = transform(transform(g, R=R), R=R.T)
    e_xyz = np.abs(back.xyz - g.xyz).max()
    e_sh = np.abs(back.f_rest - g.f_rest).max()
    print(f"  위치 {e_xyz:.3e} / SH {e_sh:.3e}")
    if max(e_xyz, e_sh) < 1e-4:
        print("  -> PASS")
    else:
        failures.append("inverse")

    # --- 7. 스케일이 log 스케일에 올바르게 반영되는가 -------------------
    print("\n[7] 균일 스케일 -> log_scale 가산")
    s = 2.5
    sc = transform(g, s=s)
    e = np.abs((sc.scale - g.scale) - np.log(s)).max()
    e_xyz = np.abs(sc.xyz - g.xyz * s).max()
    print(f"  log_scale 오차 {e:.3e} / 위치 오차 {e_xyz:.3e}")
    if max(e, e_xyz) < 1e-5:
        print("  -> PASS")
    else:
        failures.append("scale")

    # --- 8. 정규화: 목표 높이/접지/중심 ---------------------------------
    print("\n[8] 에셋 정규화 (목표 높이 0.9m)")
    norm = normalize_asset(g, target_height_m=0.9, up_axis="y")
    w, h, d = asset_dims(norm)
    lo, hi = robust_aabb(norm)
    print(f"  치수 {w:.4f} x {h:.4f} x {d:.4f} m")
    print(f"  바닥 y_min = {lo[1]:.2e}  / xz 중심 = ({(lo[0]+hi[0])/2:.2e}, {(lo[2]+hi[2])/2:.2e})")
    if abs(h - 0.9) < 1e-4 and abs(lo[1]) < 1e-5:
        print("  -> PASS")
    else:
        failures.append("normalize")

    # --- 9. 병합 ---------------------------------------------------------
    print("\n[9] 병합")
    a1 = transform(g, R=rot_y(0), t=[0, 0, 0])
    a2 = transform(g, R=rot_y(90), t=[2.0, 0, 1.0])
    m = merge([a1, a2])
    print(f"  {a1.count} + {a2.count} = {m.count}")
    if m.count == a1.count + a2.count and m.sh_degree == g.sh_degree:
        print("  -> PASS")
    else:
        failures.append("merge")

    # --- 10. 병합 결과 .ply 왕복 ----------------------------------------
    print("\n[10] 병합 장면 .ply 왕복")
    save_ply("_merged.ply", m)
    if roundtrip_check("_merged.ply", tmp="_merged2.ply"):
        print("  -> PASS")
    else:
        failures.append("merged_roundtrip")

    # --- 11. SH degree 0 (TRELLIS 출력 형식) ---------------------------
    print("\n[11] SH degree 0 파일 (f_rest 없음)")
    g0 = make_synthetic(300, deg=0)
    g0.opacity[5] = np.inf          # TRELLIS가 실제로 내보내는 비정상 값
    save_ply("_deg0.ply", g0)
    r0 = load_ply("_deg0.ply")
    print(f"  degree {r0.sh_degree} / f_rest {r0.f_rest.shape} / {r0.count}개")
    s0 = sanitize(r0)
    t0 = transform(s0, R=rot_y(45), t=[1, 0, 0], s=2.0)
    m0 = merge([s0, t0])
    ok0 = (
        r0.sh_degree == 0
        and r0.f_rest.shape == (300, 3, 0)
        and np.isfinite(s0.opacity).all()
        and m0.count == s0.count + t0.count
    )
    print(f"  sanitize 후 비유한값: {int((~np.isfinite(s0.opacity)).sum())}개")
    print(f"  변환+병합: {m0.count}개")
    if ok0:
        print("  -> PASS")
    else:
        failures.append("sh_degree_0")

    print("\n" + "=" * 62)
    print("\n[12] 색 바꾸기 (tint)")
    rng = np.random.default_rng(3)
    n = 400
    gt = Gaussians(
        xyz=rng.normal(size=(n, 3)).astype(np.float32),
        normals=np.zeros((n, 3), np.float32),
        f_dc=((rng.uniform(0.3, 0.7, size=(n, 3)) - 0.5) / SH_C0).astype(np.float32),
        f_rest=rng.normal(size=(n, 3, 3)).astype(np.float32),
        opacity=np.zeros((n, 1), np.float32),
        scale=np.full((n, 3), -3.0, np.float32),
        rot=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
    )
    orig = gt.f_dc.copy()
    red = tint(gt, [220, 40, 40])
    col = np.clip(0.5 + SH_C0 * red.f_dc, 0, 1)
    med = np.median(col, axis=0)
    flat = tint(gt, [220, 40, 40], keep_shading=False)
    fcol = 0.5 + SH_C0 * flat.f_dc
    ok = (np.array_equal(gt.f_dc, orig)                    # 원본 불변
          and np.allclose(med, [220/255, 40/255, 40/255], atol=0.03)   # 중앙값이 목표색
          and col[:, 0].std() > 0.01                          # 밝기 차이 유지
          and np.allclose(fcol, [220/255, 40/255, 40/255], atol=1e-5)  # 단색 모드
          and not red.f_rest.any())                           # 시점 의존 색 제거
    print(f"  중앙값 RGB {np.round(med*255).astype(int)} (목표 [220 40 40]), "
          f"밝기 표준편차 {col[:, 0].std():.3f}")
    if ok:
        print("  -> PASS")
    else:
        print("  -> FAIL")
        failures.append("tint")

    print("\n[13] 방 바닥·벽 (room_shell)")
    room = room_shell(4.0, 5.0, 2.6, spacing=0.04)
    lo, hi = room.xyz.min(0), room.xyz.max(0)
    col = 0.5 + SH_C0 * room.f_dc
    ok = (room.count == 100 * 125 + 100 * 65 + 2 * 125 * 65
          and lo[0] >= -2.01 and hi[0] <= 2.01 and lo[2] >= -2.51 and hi[2] <= 2.51
          and lo[1] >= -0.01 and hi[1] <= 2.6
          and hi[2] < 2.5                                   # 앞벽(카메라 쪽) 없음
          and col.min() >= 0 and col.max() <= 1
          and room.sh_degree == 0)
    k3 = room_shell(4.0, 5.0, sh_k=3)
    ok &= k3.sh_degree == 1 and not k3.f_rest.any()
    try:
        merge([k3, gt])                                     # 차수를 맞추면 병합된다 (gt 는 1차)
    except ValueError:
        ok = False
    try:
        merge([room, gt]); ok = False                       # 차수가 다르면 거부해야 한다
    except ValueError:
        pass
    print(f"  가우시안 {room.count:,}개, x {lo[0]:.2f}~{hi[0]:.2f}, "
          f"y {lo[1]:.3f}~{hi[1]:.2f}, z {lo[2]:.2f}~{hi[2]:.2f}")
    if ok:
        print("  -> PASS")
    else:
        print("  -> FAIL")
        failures.append("room_shell")

    if failures:
        print(f"FAIL — 실패 항목: {failures}")
    else:
        print("ALL PASS")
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

    if cmd == "roundtrip":
        if len(argv) < 3:
            print("사용법: python gs_ops.py roundtrip <file.ply>")
            return 1
        print(f"왕복 테스트: {argv[2]}")
        return 0 if roundtrip_check(argv[2]) else 1

    if cmd == "info":
        if len(argv) < 3:
            print("사용법: python gs_ops.py info <file.ply>")
            return 1
        g = load_ply(argv[2])
        w, h, d = asset_dims(g)
        lo, hi = robust_aabb(g)
        print(f"가우시안      : {g.count:,}")
        print(f"SH degree     : {g.sh_degree}  (f_rest K={g.f_rest.shape[2]})")
        print(f"치수 (1~99%)  : {w:.3f} x {h:.3f} x {d:.3f}")
        print(f"AABB lo       : {np.round(lo, 3)}")
        print(f"AABB hi       : {np.round(hi, 3)}")
        print(f"log_scale     : min {g.scale.min():.3f}  max {g.scale.max():.3f}")
        fin = g.opacity[np.isfinite(g.opacity)]
        n_bad = int((~np.isfinite(g.opacity)).sum())
        print(f"opacity(logit): min {fin.min():.3f}  max {fin.max():.3f}")
        if n_bad:
            print(f"  ** 비유한 opacity {n_bad}개 — sanitize() 권장")
        return 0

    print(f"알 수 없는 명령: {cmd}")
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
