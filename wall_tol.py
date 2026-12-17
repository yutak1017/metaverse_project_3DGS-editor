"""wall_tol.py — 사후 개선 버전 비교: 방 경계에 1cm 허용 오차를 둔 검증기 (LLM·GPU 불필요).

고정하는 것   저장된 LLM 후보(results_*.json), 후보 라벨(cand_labels.csv), 평가셋, 채점 방식
바꾸는 것     제안 방식의 검증기 하나
    v0 (본실험)  방 경계 허용 오차 0
    v1 (개선판)  벽·천장을 1cm 바깥으로 본다 (방 가로·깊이 +2cm, 높이 +1cm). 바닥(BELOW_FLOOR)은 그대로.
               관통 5cm·받침 3cm 기준도 그대로다.

v1 은 실험 결과를 본 뒤 만든 것이므로 '사후 개선 버전'으로만 보고한다.
"""

from __future__ import annotations

import copy

import experiment as ex
from validator import Validator

WALL_TOL_M = 0.01


def make_validator(room: dict, wall_tol: float) -> Validator:
    r = dict(room)
    r["width"] = room["width"] + 2 * wall_tol
    r["depth"] = room["depth"] + 2 * wall_tol
    if "height" in room:
        r["height"] = room["height"] + wall_tol
    return Validator(r)


def rejudge(runs, items, base, wall_tol: float) -> list[list[dict]]:
    """같은 후보에 대해 제안 방식의 판정만 새 검증기로 다시 한다 (기본 방식 기록은 그대로)."""
    v = make_validator(base.room, wall_tol)
    by_id = {i["id"]: i for i in items}
    out = []
    for recs in runs:
        new = []
        for rec in recs:
            r = copy.deepcopy(rec)
            if rec.get("cand") is not None:
                sc = ex.make_start(base, by_id[rec["id"]])
                r["proposed"] = ex._run_mode(sc, rec["cand"], "proposed", v)
            new.append(r)
        out.append(new)
    return out


def compare(pattern: str = "results_run*.json", wall_tol: float = WALL_TOL_M, base=None, items=None):
    import scene as scene_mod
    base = base or scene_mod.Scene.load("assets_resolved.json")
    items = items or ex.load_items()
    labels = ex.load_labels()
    runs0 = ex.load_runs(pattern)
    runs1 = rejudge(runs0, items, base, wall_tol)

    def total(runs):
        acc = None
        for recs in runs:
            s, pend = ex.score_run(recs, items, base, labels)
            assert not pend, "라벨 대기 후보가 있음"
            p = s["proposed"]
            if acc is None:
                acc = {k: list(v) for k, v in p.items()}
            else:
                for k, v in p.items():
                    acc[k][0] += v[0]; acc[k][1] += v[1]
        return acc

    a, b = total(runs0), total(runs1)
    changed = []
    for r0, r1 in zip(sum(runs0, []), sum(runs1, [])):
        if r0["proposed"]["outcome"] != r1["proposed"]["outcome"]:
            changed.append((r0["run"], r0["id"], r0["utt"], r0["proposed"]["outcome"], r1["proposed"]["outcome"]))
    return a, b, changed


def fmt(x):
    n, d = x
    return "해당 없음" if d == 0 else f"{100*n/d:.0f}% ({n}/{d})"


if __name__ == "__main__":
    names = [("interp", "해석 정확도"), ("silent_spatial", "공간 위반 실행"), ("false_reject", "오거부율"),
             ("missed", "미탐지율"), ("success", "최종 편집 성공률"), ("correct_reject", "올바른 거부율")]
    for pat, title in (("results_run*.json", "본실험 (장면 정보 있음)"),
                       ("results_noscene_run*.json", "장면 정보 제거 실험")):
        a, b, ch = compare(pat)
        print(f"\n=== {title}: 제안 방식, 검증기 v0(경계 0) vs v1(경계 1cm) ===")
        print(f"{'지표':18s} | {'v0':16s} | {'v1':16s}")
        for k, nm in names:
            print(f"{nm:18s} | {fmt(a[k]):16s} | {fmt(b[k]):16s}")
        print("판정이 바뀐 기록:", len(ch))
        for c in ch:
            print("   ", c)
