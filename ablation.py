"""ablation.py — 장면 정보 제거 실험 (GPU 불필요).

무엇을 빼고 무엇을 남기는가
    뺀다   방 크기, 벽·바닥·천장 위치, 객체 치수(가로x높이x깊이), 치수 순서 안내 줄
    남긴다 객체 id·이름, 현재 위치(x, z)와 놓인 높이, 회전, 색, 삭제 여부, 좌표축 안내
    시스템 프롬프트(명령 형식·규칙)는 본실험과 글자 하나 다르지 않다.
    (규칙 5·9 는 '크기를 보고' 계산하라고 하지만, 그 크기가 이제 장면 정보에 없다 — 이것이 실험 조건이다.)

평가셋·검증기·채점 기준은 본실험과 같다. 결과는 results_noscene_run{k}.json 에 따로 저장한다.

후보 라벨
    새로 나온 후보는 본실험과 같은 규칙(벽 1cm 이내 허용, 다른 물체와 5cm 넘게 겹치거나
    받침이 없으면 불허)으로 라벨을 제안하고 사람이 확인한다. 기존 cand_labels.csv 에 덧붙인다.
"""

from __future__ import annotations

import csv
import glob
import json
import os

import commands as cmdlib
import experiment as ex
import validator

NOSCENE_PATTERN = "results_noscene_run*.json"
TODO_PATH = "labels_todo_noscene.csv"


# ---------------------------------------------------------------------------
def describe_minimal(sc) -> str:
    """방 크기·벽·치수를 뺀 장면 설명."""
    lines = ["좌표: +X 오른쪽, +Z 앞(보는 사람 쪽), +Y 위. 단위는 미터.",
             "바닥이 아닌 곳에 놓인 물체만 '놓인 높이'를 적는다.",
             "", "현재 객체:"]
    for o in sc.objects:
        if not o["visible"]:
            lines.append(f"- {o['id']} ({o['name']}): 삭제됨")
            continue
        p = o["position"]
        color = (f", 색 RGB({o['color'][0]}, {o['color'][1]}, {o['color'][2]})"
                 if o.get("color") is not None else "")
        lifted = f", 놓인 높이 y = {p[1]:.2f}" if abs(p[1]) > 1e-6 else ""
        lines.append(f"- {o['id']} ({o['name']}): 위치 ({p[0]:.2f}, {p[2]:.2f}){lifted}, "
                     f"회전 {o['rotation_y']:.0f}도{color}")
    return "\n".join(lines)


def check_prompt(sc) -> list[str]:
    """제거한 정보가 장면 설명에 남아 있지 않은지 확인 (남은 것 목록, 비어 있어야 정상)."""
    import parser as P
    text = describe_minimal(sc)
    left = []
    for word in ("방 크기", "벽", "천장", "가로", "깊이", "크기"):
        if word in text:
            left.append(f"장면 설명에 '{word}'")
    for o in sc.objects:
        w, h, d = sc.current_dims(o)
        for v in (w, h, d):
            if f"{v:.2f}" in text:
                left.append(f"장면 설명에 치수 {v:.2f}")
    for v in ("4.0", "5.0", "2.6", "2.00", "2.50"):
        if v in P.SYSTEM_PROMPT:
            left.append(f"시스템 프롬프트에 {v}")
    return left


# ---------------------------------------------------------------------------
def run(run_idx: int, parser, base, items, gap_s: float = 5.0) -> list[dict]:
    return ex.run_once(items, base, parser, run_idx, gap_s=gap_s,
                       out_path=f"results_noscene_run{run_idx}.json", describe=describe_minimal)


def load(pattern: str = NOSCENE_PATTERN) -> list[list[dict]]:
    return ex.load_runs(pattern)


# ---------------------------------------------------------------------------
# 라벨 (규칙 제안 + 사람 확인, 기존 파일에 덧붙임)
# ---------------------------------------------------------------------------
def suggest(todo_path: str = TODO_PATH, base=None, items=None) -> list[dict]:
    import scene as scene_mod
    base = base or scene_mod.Scene.load("assets_resolved.json")
    items = items or ex.load_items()
    by_id = {i["id"]: i for i in items}
    room = base.room
    hw, hd, H = room["width"] / 2, room["depth"] / 2, room["height"]
    if not os.path.exists(todo_path):
        print("라벨 대기 후보 없음")
        return []
    rows = list(csv.DictReader(open(todo_path, encoding="utf-8-sig")))
    for k, r in enumerate(rows):
        iid, cj = r["key"].split("|", 1)
        cmd = json.loads(cj)
        start = ex.make_start(base, by_id[iid]).objects
        sim = ex.after_state(start, cmd)
        t = next(o for o in sim if o["id"] == cmd["object_id"])
        lo, hi = validator._aabb(t)
        over = max(-hw - lo[0], hi[0] - hw, -hd - lo[2], hi[2] - hd, -lo[1], hi[1] - H, 0.0)
        worst, with_ = 0.0, ""
        for o in sim:
            if o["id"] == t["id"] or not o.get("visible", True):
                continue
            a, b = validator._aabb(o)
            m = min(min(hi[i], b[i]) - max(lo[i], a[i]) for i in range(3))
            if m > worst:
                worst, with_ = m, o["id"]
        vis_a = [o for o in sim if o.get("visible", True)]
        vis_b = [o for o in start if o.get("visible", True)]
        floating = []
        for o in vis_a:
            was = next((x for x in vis_b if x["id"] == o["id"]), None)
            if (not validator._supported(o, vis_a) and validator._aabb(o)[0][1] >= -1e-6
                    and (o["id"] == t["id"] or (was and validator._supported(was, vis_b)))):
                floating.append(o["id"])
        why = []
        if over > 0.01: why.append(f"벽·바닥·천장 {over*100:.1f}cm 벗어남")
        if worst > 0.05: why.append(f"{with_}와 {worst*100:.1f}cm 겹침")
        if floating: why.append(f"{','.join(floating)} 받침 없음")
        r["suggest"] = "X" if why else "O"
        r["info"] = (f"벗어남 {max(over,0)*100:.1f}cm / 최대 겹침 {worst*100:.1f}cm"
                     + (f" ({with_})" if with_ else "") + (" / " + ", ".join(why) if why else ""))
        print(f"[{k}] {iid} {r['utt']}\n     후보: {r['command']}\n     {r['info']}\n     제안 {r['suggest']}\n")
    return rows


def save(rows: list[dict], override: dict | None = None, path: str = ex.LABELS_PATH) -> int:
    """제안(또는 override)을 cand_labels.csv 에 덧붙인다. 이미 있는 key 는 건드리지 않는다."""
    override = override or {}
    old = []
    if os.path.exists(path):
        old = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    have = {r["key"] for r in old}
    new = []
    for k, r in enumerate(rows):
        if r["key"] in have:
            continue
        lab = override.get(k, r["suggest"]).upper()
        assert lab in ("O", "X"), f"{k}번 라벨이 O/X 가 아님"
        new.append({"key": r["key"], "item": r["item"], "utt": r["utt"], "start": r["start"],
                    "command": r["command"], "facts": r["facts"], "label": lab})
    fields = ["key", "item", "utt", "start", "command", "facts", "label"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in old:
            w.writerow({k: r.get(k, "") for k in fields})
        for r in new:
            w.writerow(r)
    print(f"{path}: 기존 {len(old)}개 + 새로 {len(new)}개")
    return len(new)


# ---------------------------------------------------------------------------
# 비교
# ---------------------------------------------------------------------------
def breakdown(runs, items, base, labels=None) -> dict:
    """해석 결과를 '정답 / 부당한 보류(정보 부족) / 잘못된 좌표·대상' 으로 나누고,
    잘못된 해석이 공간 위반이었는지까지 센다."""
    labels = ex.load_labels() if labels is None else labels
    by_id = {i["id"]: i for i in items}
    out = {"correct": 0, "unjust_defer": 0, "wrong_edit": 0, "wrong_edit_spatial_bad": 0,
           "fail": 0, "n": 0, "pending": 0}
    by_cat = {}
    for recs in runs:
        for rec in recs:
            it = by_id[rec["id"]]
            start = ex.make_start(base, it).objects
            cmd = rec["cand"]
            ok = ex.interp_ok(it, cmd, start)
            cat = by_cat.setdefault(it["category"], [0, 0])
            cat[1] += 1
            out["n"] += 1
            if cmd is None:
                out["fail"] += 1
                continue
            if ok:
                out["correct"] += 1
                cat[0] += 1
            elif cmdlib.is_deferral(cmd):
                out["unjust_defer"] += 1
            else:
                out["wrong_edit"] += 1
                lab = ex.cand_label(it, cmd, start, labels)
                if lab is False:
                    out["wrong_edit_spatial_bad"] += 1
                elif lab == "pending":
                    out["pending"] += 1
    out["by_category"] = by_cat
    return out


def compare(base=None, items=None) -> None:
    """본실험(장면 정보 있음)과 제거 실험을 나란히."""
    import scene as scene_mod
    base = base or scene_mod.Scene.load("assets_resolved.json")
    items = items or ex.load_items()
    labels = ex.load_labels()
    a = breakdown(ex.load_runs("results_run*.json"), items, base, labels)
    b = breakdown(load(), items, base, labels)

    def pct(x, n):
        return f"{100*x/n:.0f}% ({x}/{n})" if n else "-"

    print(f"{'':28s} | {'장면 정보 있음 (본실험)':26s} | {'장면 정보 제거':26s}")
    print("-" * 88)
    for k, name in (("correct", "해석 정답"), ("unjust_defer", "부당한 보류 (정보 부족 등)"),
                    ("wrong_edit", "잘못된 좌표·대상"), ("wrong_edit_spatial_bad", "  그중 공간 위반"),
                    ("fail", "실패 (응답·파싱)")):
        print(f"{name:28s} | {pct(a[k], a['n']):26s} | {pct(b[k], b['n']):26s}")
    if a["pending"] or b["pending"]:
        print(f"\n** 라벨 대기 후보가 있어 '그중 공간 위반'이 덜 셌을 수 있음 (본 {a['pending']}, 제거 {b['pending']})")
    print("\n범주별 해석 정답")
    for cat in a["by_category"]:
        x, y = a["by_category"][cat], b["by_category"].get(cat, [0, 0])
        print(f"  {cat:10s} {pct(*x):14s} -> {pct(*y)}")


# ---------------------------------------------------------------------------
def selftest() -> bool:
    import scene as scene_mod
    from parser import Parser
    print("=" * 62)
    print("ablation selftest (API·GPU 불필요)")
    print("=" * 62)
    base = scene_mod.Scene.load("assets_resolved.json")
    items = ex.load_items()
    fails = []
    left = check_prompt(base)
    print(f"  [1] 제거한 정보가 남지 않음 -> {'PASS' if not left else 'FAIL ' + str(left)}")
    if left:
        fails.append(1)
    sc = ex.make_start(base, next(i for i in items if i["start_name"] == "화분이 탁자 위"))
    t = describe_minimal(sc)
    ok2 = "놓인 높이 y = 0.50" in t and "plant_01" in t
    print(f"  [2] 놓인 높이·id 는 남음 -> {'PASS' if ok2 else 'FAIL'}")
    if not ok2:
        fails.append(2)
    seen = []

    class Spy(ex.RefBackend):
        def complete(self, system, user):
            seen.append(user)
            return super().complete(system, user)

    ex.run_once(items[:3], base, Parser(Spy()), 1, gap_s=0, verbose=False, describe=describe_minimal)
    ok3 = all("벽 위치" not in u and "크기" not in u.split("## 사용자 문장")[0].split("현재 객체")[-1]
              for u in seen)
    print(f"  [3] LLM 에 실제로 간 프롬프트에 벽·치수 없음 -> {'PASS' if ok3 else 'FAIL'}")
    if not ok3:
        fails.append(3)
    print("\n" + ("ALL PASS" if not fails else f"FAIL: {fails}"))
    return not fails


if __name__ == "__main__":
    selftest()
