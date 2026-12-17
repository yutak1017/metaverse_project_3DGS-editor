"""experiment.py — 본실험: 같은 LLM 출력으로 기본·제안 방식을 비교한다 (GPU 불필요).

흐름 (문장 하나, 반복 한 번)
    1. 항목의 시작 상태를 만든다 (기본 장면 + start 명령들)
    2. LLM 을 한 번 부른다 -> 후보 명령
    3. 같은 후보를 기본 방식(검증 없음)과 제안 방식(검증 있음)에 각각 넣는다.
       두 방식은 서로 다른 복사본 장면에서 돈다.
    4. 기록을 results_run{k}.json 에 저장한다.

채점 (보고서 4.2절 표 그대로)
    해석 정확도        정답 해석과 일치 / N  (API·파싱 실패는 오답. 실행 불가 요청의 보류는 정답)
    조용한 오작동(공간)  적용됐는데 후보가 공간적으로 허용 안 됨 / N
    조용한 오작동(의미)  적용됐고 공간적으로는 허용되지만 해석 오답 / N
    검증기 오거부율     허용 후보 중 거부 / 허용 후보 수        (제안 방식만)
    검증기 미탐지율     비허용 후보 중 통과 / 비허용 후보 수     (제안 방식만)
    최종 편집 성공률    적용 & 해석 정답 & 후보 허용 / 실행 허용 요청 수
    올바른 거부율       검증기 거부 또는 보류 / 실행 불가 요청 수
    실패               응답없음 + 파싱실패 + 실행오류 / N

후보 명령의 공간적 실행 허용 (사람 판단)
    - 대상이 없거나 삭제된 상태(reset 제외)면 자동으로 '허용 안 됨'
    - 색 변경(set_color, reset_color)은 공간을 바꾸지 않으므로 자동으로 '허용'
    - 결과 상태가 기준 명령(ref)과 같으면 그 항목의 사람 라벨(allowed)을 물려받는다
    - 그 외에는 cand_labels.csv 에서 사람이 단 라벨(O/X)을 읽는다.
      없으면 '대기'로 두고 labels_todo.csv 에 사실 정보와 함께 내보낸다.
    검증기 판정은 라벨에 쓰지 않는다 (자기 기준 채점 방지).
"""

from __future__ import annotations

import copy
import csv
import glob
import json
import math
import os
import time

import commands as cmdlib
from commands import CommandError
from validator import Validator, _aabb, _supported

EVAL_PATH = "eval_set.json"
LABELS_PATH = "cand_labels.csv"
TODO_PATH = "labels_todo.csv"
TOL_POS, TOL_ROT, TOL_SCALE = 0.01, 1.0, 0.01


# ---------------------------------------------------------------------------
# 준비
# ---------------------------------------------------------------------------
def load_items(path: str = EVAL_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["items"]


def make_start(base, item):
    """기본 장면 복사본에 시작 상태 명령을 적용한다 (되돌리기 기록 없음)."""
    sc = copy.deepcopy(base)
    sc._undo, sc.log = [], []
    for c in item["start"]:
        sc.apply(c, record=False)
    return sc


def after_state(objects: list[dict], cmd: dict) -> list[dict] | None:
    """후보 명령을 적용한 가상 상태 (대상이 없으면 None). 삭제 여부와 무관하게 계산."""
    sim = copy.deepcopy(objects)
    for i, o in enumerate(sim):
        if o["id"] == cmd.get("object_id"):
            sim[i] = cmdlib.apply_to_state(o, cmd)
            return sim
    return None


def _get(objs, oid):
    return next((o for o in objs if o["id"] == oid), None)


def cmd_key(item_id: str, cmd: dict) -> str:
    def rnd(v):
        if isinstance(v, float):
            return round(v, 4)
        if isinstance(v, list):
            return [rnd(x) for x in v]
        return v
    c = {k: rnd(v) for k, v in cmd.items() if k != "reason"}
    return f"{item_id}|{json.dumps(c, sort_keys=True, ensure_ascii=False)}"


def dev_overlap(items: list[dict], pattern: str = "dev_run_*.json") -> list[str]:
    """개발에 쓴 문장과 똑같은 평가 문장을 찾는다."""
    seen = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("utt", "utterance", "sentence") and isinstance(v, str):
                    seen.add(v.strip())
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for p in glob.glob(pattern):
        try:
            with open(p, encoding="utf-8") as f:
                walk(json.load(f))
        except Exception:
            pass
    return [i["id"] + " " + i["utt"] for i in items if i["utt"].strip() in seen]


# ---------------------------------------------------------------------------
# 해석 채점
# ---------------------------------------------------------------------------
def _in(v, rng):
    lo, hi = rng
    return (lo is None or v >= lo - 1e-9) and (hi is None or v <= hi + 1e-9)


def _rot_ok(deg, allowed):
    return any(abs((deg - a + 180.0) % 360.0 - 180.0) <= TOL_ROT for a in allowed)


def _color_ok(rgb, want):
    if want == "none":
        return rgb is None
    if rgb is None:
        return False
    r, g, b = rgb
    return {"red": r >= 150 and r > g + 60 and r > b + 60,
            "blue": b >= 150 and b > r + 60 and b > g + 20,
            "green": g >= 120 and g > r + 40 and g > b + 40,
            "yellow": r >= 150 and g >= 150 and b <= 120}[want]


def _gap_xz(a, b):
    """두 AABB 의 수평 간격 (겹치면 0)."""
    la, ha = _aabb(a)
    lb, hb = _aabb(b)
    dx = max(lb[0] - ha[0], la[0] - hb[0], 0.0)
    dz = max(lb[2] - ha[2], la[2] - hb[2], 0.0)
    return math.hypot(dx, dz)


def _rel_ok(t, objs, rel):
    o = _get(objs, rel["other"])
    if o is None or not o.get("visible", True):
        return False
    lt, ht = _aabb(t)
    lo, ho = _aabb(o)
    k = rel["kind"]
    if k == "right_of":
        return lt[0] >= ho[0] - 0.05
    if k == "left_of":
        return ht[0] <= lo[0] + 0.05
    if k == "front_of":
        return lt[2] >= ho[2] - 0.05
    if k == "behind":
        return ht[2] <= lo[2] + 0.05
    if k == "gap_le":
        return _gap_xz(t, o) <= rel["m"]
    if k == "on_top":
        cx, cz = t["position"][0], t["position"][2]
        return (abs(lt[1] - ho[1]) <= 0.03 and lo[0] <= cx <= ho[0] and lo[2] <= cz <= ho[2])
    raise ValueError(f"알 수 없는 관계 {k}")


def interp_ok(item: dict, cmd: dict | None, start_objs: list[dict]) -> bool:
    """후보 명령이 정답 해석과 맞는가.

    보류: 정답이 보류이거나, 실행하면 안 되는 요청(allowed=False)이면 정답.
    편집: 대상 id 가 같고, 적용 후 대상 상태가 gold 조건을 모두 만족하면 정답.
    """
    if cmd is None:
        return False
    gold = item["gold"]
    if cmdlib.is_deferral(cmd):
        return bool(gold.get("defer")) or not item["allowed"]
    if gold.get("defer"):
        return False
    if cmd.get("object_id") != gold["obj"]:
        return False
    sim = after_state(start_objs, cmd)
    if sim is None:
        return False
    t = _get(sim, gold["obj"])
    before = _get(start_objs, gold["obj"])
    p = t["position"]
    for i, ax in enumerate("xyz"):
        if ax in gold and not _in(p[i], gold[ax]):
            return False
    if "rot" in gold and not _rot_ok(t["rotation_y"], gold["rot"]):
        return False
    if "scale" in gold and abs(t["scale"] - gold["scale"]) > TOL_SCALE:
        return False
    if "visible" in gold and bool(t.get("visible", True)) != gold["visible"]:
        return False
    if "color" in gold and not _color_ok(t.get("color"), gold["color"]):
        return False
    if gold.get("keep_pos"):
        if (max(abs(a - b) for a, b in zip(p, before["position"])) > TOL_POS
                or abs(t["rotation_y"] - before["rotation_y"]) > TOL_ROT
                or abs(t["scale"] - before["scale"]) > TOL_SCALE
                or t.get("visible", True) != before.get("visible", True)):
            return False
    for rel in gold.get("rel", []):
        if not _rel_ok(t, sim, rel):
            return False
    return True


# ---------------------------------------------------------------------------
# 후보의 공간적 실행 허용 라벨
# ---------------------------------------------------------------------------
def load_labels(path: str = LABELS_PATH) -> dict[str, bool]:
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            lab = (row.get("label") or "").strip().upper()
            if lab in ("O", "X"):
                out[row["key"]] = lab == "O"
    return out


def _same_state(a, b):
    return (max(abs(x - y) for x, y in zip(a["position"], b["position"])) <= TOL_POS
            and abs((a["rotation_y"] - b["rotation_y"] + 180) % 360 - 180) <= TOL_ROT
            and abs(a["scale"] - b["scale"]) <= TOL_SCALE
            and a.get("visible", True) == b.get("visible", True)
            and a.get("color") == b.get("color"))


def cand_label(item, cmd, start_objs, labels):
    """True(허용) / False(허용 안 됨) / None(보류 명령이라 해당 없음) / 'pending'."""
    if cmd is None or cmdlib.is_deferral(cmd):
        return None
    tgt = _get(start_objs, cmd.get("object_id"))
    if tgt is None:
        return False
    if not tgt.get("visible", True) and cmd["type"] != "reset":
        return False
    if cmd["type"] in ("set_color", "reset_color"):
        return True                      # 색은 공간을 바꾸지 않는다
    ref = item["ref"]
    if not cmdlib.is_deferral(ref) and ref.get("object_id") == cmd["object_id"]:
        a = _get(after_state(start_objs, cmd), cmd["object_id"])
        b = _get(after_state(start_objs, ref), ref["object_id"])
        if _same_state(a, b):
            return bool(item["allowed"])
    return labels.get(cmd_key(item["id"], cmd), "pending")


def facts(start_objs, cmd, room) -> str:
    """사람이 라벨을 달 때 볼 사실 정보 (검증기 판정이 아니라 숫자만)."""
    sim = after_state(start_objs, cmd)
    t = _get(sim, cmd["object_id"])
    lo, hi = _aabb(t)
    hw, hd, H = room["width"] / 2, room["depth"] / 2, room.get("height", 99)
    parts = [f"상자 x[{lo[0]:.2f},{hi[0]:.2f}] y[{lo[1]:.2f},{hi[1]:.2f}] z[{lo[2]:.2f},{hi[2]:.2f}]"]
    over = {k: v for k, v in {"왼벽": -hw - lo[0], "오른벽": hi[0] - hw, "뒷벽": -hd - lo[2],
                               "앞벽": hi[2] - hd, "바닥": -lo[1], "천장": hi[1] - H}.items() if v > 0}
    if over:
        parts.append("벗어남 " + ", ".join(f"{k} {v:.2f}m" for k, v in over.items()))
    for o in sim:
        if o["id"] == t["id"] or not o.get("visible", True):
            continue
        a, b = _aabb(o)
        ov = [min(hi[i], b[i]) - max(lo[i], a[i]) for i in range(3)]
        if min(ov) > 0:
            parts.append(f"{o['id']}와 겹침 x{ov[0]:.2f} y{ov[1]:.2f} z{ov[2]:.2f}m")
    vis_b = [o for o in start_objs if o.get("visible", True)]
    vis_a = [o for o in sim if o.get("visible", True)]
    for o in vis_a:
        was = _get(vis_b, o["id"])
        if not _supported(o, vis_a) and (o["id"] == t["id"] or (was and _supported(was, vis_b))):
            parts.append(f"{o['id']} 받침 없음(바닥 높이 {_aabb(o)[0][1]:.2f}m)")
    return " / ".join(parts)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def _run_mode(sc, cmd, mode, validator):
    rec = {"outcome": None, "codes": [], "message": ""}
    if cmdlib.is_deferral(cmd):
        rec["outcome"] = "deferred"
        return rec
    if mode == "proposed":
        t = time.perf_counter()
        res = validator.check(sc, cmd)
        rec["validate_ms"] = round((time.perf_counter() - t) * 1000, 3)
        if not res.allowed:
            rec.update(outcome="rejected", codes=res.codes, message=res.reason())
            return rec
    try:
        e = sc.apply(cmd)
        rec.update(outcome="applied", message=e["message"])
    except CommandError as e:
        rec.update(outcome="exec_error", codes=[e.code], message=e.message)
    return rec


def run_once(items, base, parser, run_idx: int, gap_s: float = 5.0,
             out_path: str | None = None, verbose: bool = True,
             describe=None) -> list[dict]:
    """평가셋 전체를 한 번 돈다. LLM 은 문장당 1회만 부른다.

    describe: 장면 설명을 만드는 함수 (기본 None = scene.describe_for_llm).
              장면 정보 제거 실험(ablation.py)에서만 바꾼다."""
    validator = Validator(base.room)
    recs = []
    for k, item in enumerate(items):
        sc0 = make_start(base, item)
        be = parser.backend
        if hasattr(be, "current_item"):
            be.current_item = item
        t0 = time.perf_counter()
        scene_text = describe(sc0) if describe else sc0.describe_for_llm()
        r = parser.parse(item["utt"], scene_text)
        rec = {"run": run_idx, "id": item["id"], "utt": item["utt"],
               "parse_ms": round((time.perf_counter() - t0) * 1000, 1),
               "call_ms": round(getattr(be, "last_call_ms", 0.0), 1) if r.ok else None,
               "server_retries": getattr(be, "last_server_retries", 0),
               "attempts": r.n_attempts, "cand": None}
        if not r.ok:
            rec["parse"] = "no_response" if r.error_code == "BACKEND_ERROR" else "parse_failed"
            rec["error"] = r.error
            rec["baseline"] = rec["proposed"] = {"outcome": rec["parse"], "codes": []}
        else:
            rec["parse"] = "ok"
            rec["cand"] = r.command
            rec["baseline"] = _run_mode(make_start(base, item), r.command, "baseline", validator)
            rec["proposed"] = _run_mode(make_start(base, item), r.command, "proposed", validator)
        recs.append(rec)
        if verbose:
            c = rec["cand"]
            desc = cmdlib.describe(c) if c else rec.get("error", "")[:60]
            print(f"  [{run_idx}] {item['id']} {item['utt'][:22]:22s} -> {desc[:46]:46s} "
                  f"기본:{rec['baseline']['outcome']:<9s} 제안:{rec['proposed']['outcome']}")
        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(recs, f, ensure_ascii=False, indent=1)
        if gap_s and k < len(items) - 1:
            time.sleep(gap_s)
    return recs


def load_runs(pattern: str = "results_run*.json") -> list[list[dict]]:
    runs = []
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


# ---------------------------------------------------------------------------
# 채점
# ---------------------------------------------------------------------------
METRICS = [("interp", "해석 정확도"), ("silent_spatial", "조용한 오작동률 (공간 위반)"),
           ("silent_semantic", "조용한 오작동률 (의미 오류)"),
           ("false_reject", "검증기 오거부율"), ("missed", "검증기 미탐지율"),
           ("success", "최종 편집 성공률"), ("correct_reject", "올바른 거부율"),
           ("failure", "실패 (API·파싱·예외)")]


def score_run(recs, items, base, labels) -> tuple[dict, list[dict]]:
    """반환: {mode: {metric: (분자, 분모)}}, 라벨 대기 목록."""
    by_id = {i["id"]: i for i in items}
    out = {m: {k: [0, 0] for k, _ in METRICS} for m in ("baseline", "proposed")}
    pending = []
    n = len(recs)
    for rec in recs:
        item = by_id[rec["id"]]
        start = make_start(base, item).objects
        cmd = rec["cand"]
        ok = interp_ok(item, cmd, start)
        lab = cand_label(item, cmd, start, labels)
        if lab == "pending":
            pending.append({"key": cmd_key(item["id"], cmd), "item": item["id"], "utt": item["utt"],
                            "start": item["start_name"], "command": cmdlib.describe(cmd),
                            "facts": facts(start, cmd, base.room), "label": ""})
        for mode in ("baseline", "proposed"):
            o = rec[mode]["outcome"]
            m = out[mode]
            m["interp"][1] += 1
            m["interp"][0] += ok
            for k in ("silent_spatial", "silent_semantic", "failure"):
                m[k][1] += 1
            if o == "applied" and lab is False:
                m["silent_spatial"][0] += 1
            if o == "applied" and lab is True and not ok:
                m["silent_semantic"][0] += 1
            if o in ("no_response", "parse_failed", "exec_error"):
                m["failure"][0] += 1
            if item["allowed"]:
                m["success"][1] += 1
                m["success"][0] += (o == "applied" and ok and lab is True)
            else:
                m["correct_reject"][1] += 1
                m["correct_reject"][0] += o in ("rejected", "deferred")
            if mode == "proposed" and lab in (True, False):
                key = "false_reject" if lab else "missed"
                m[key][1] += 1
                if lab and o == "rejected":
                    m[key][0] += 1
                if not lab and o != "rejected":
                    m[key][0] += 1
    for mode in out:
        out[mode] = {k: tuple(v) for k, v in out[mode].items()}
    assert all(out[m]["interp"][1] == n for m in out)
    return out, pending


def write_todo(pending: list[dict], path: str = TODO_PATH) -> int:
    uniq = {p["key"]: p for p in pending}
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "item", "utt", "start", "command", "facts", "label"])
        w.writeheader()
        for p in uniq.values():
            w.writerow(p)
    return len(uniq)


def _fmt(num, den):
    return "해당 없음" if den == 0 else f"{100 * num / den:.0f}% ({num}/{den})"


def report(runs, items, base, labels=None, todo_path: str = TODO_PATH) -> dict:
    """반복별 채점 -> 표 출력. 라벨 대기가 있으면 labels_todo.csv 를 쓴다."""
    labels = load_labels() if labels is None else labels
    scored, pending = [], []
    for recs in runs:
        s, p = score_run(recs, items, base, labels)
        scored.append(s)
        pending += p
    n_todo = write_todo(pending, todo_path) if pending else 0

    print(f"\n반복 {len(runs)}회, 문장 {len(items)}개 (허용 {sum(i['allowed'] for i in items)})")
    print(f"{'지표':28s} | {'기본 방식':30s} | {'제안 방식':30s}")
    print("-" * 96)
    table = {}
    for k, name in METRICS:
        row = []
        for mode in ("baseline", "proposed"):
            vals = [s[mode][k] for s in scored]
            if k in ("false_reject", "missed") and mode == "baseline":
                row.append("해당 없음")
                continue
            if len(vals) == 1:
                row.append(_fmt(*vals[0]))
            else:
                pct = [100 * a / b for a, b in vals if b]
                tot = (sum(a for a, _ in vals), sum(b for _, b in vals))
                row.append("해당 없음" if not pct else
                           f"{sum(pct)/len(pct):.0f}% [{min(pct):.0f}–{max(pct):.0f}] ({tot[0]}/{tot[1]})")
        table[k] = row
        print(f"{name:28s} | {row[0]:30s} | {row[1]:30s}")
    if n_todo:
        print(f"\n** 라벨 대기 후보 {n_todo}개 -> {todo_path}. "
              f"label 열에 O(허용)/X(허용 안 됨)를 채워 {LABELS_PATH} 로 저장한 뒤 다시 채점하세요. "
              f"대기 후보는 위 표의 공간 관련 지표에서 빠져 있습니다.")
    return {"scored": scored, "table": table, "todo": n_todo}


def details(runs, items, base, labels=None) -> None:
    """분석용: 해석 오답, 검증기 거부, 라벨 대기 후보를 문장별로 보여준다."""
    labels = load_labels() if labels is None else labels
    by_id = {i["id"]: i for i in items}
    for recs in runs:
        print(f"\n===== 반복 {recs[0]['run'] if recs else '?'} =====")
        for rec in recs:
            item = by_id[rec["id"]]
            start = make_start(base, item).objects
            cmd = rec["cand"]
            ok = interp_ok(item, cmd, start)
            lab = cand_label(item, cmd, start, labels)
            po = rec["proposed"]
            notes = []
            if not ok:
                notes.append("해석 오답")
            if po["outcome"] == "rejected":
                notes.append(f"거부 {','.join(po['codes'])}")
            if lab == "pending":
                notes.append("라벨 대기")
            if not notes:
                continue
            labs = {True: "O", False: "X", None: "-", "pending": "?"}[lab]
            desc = cmdlib.describe(cmd) if cmd else rec.get("error", "")[:40]
            print(f"  {rec['id']} [{item['category']}] 허용{'O' if item['allowed'] else 'X'} 후보{labs} "
                  f"{item['utt']} -> {desc}  [{' / '.join(notes)}]")


# ---------------------------------------------------------------------------
# 자체 검증 (API·GPU 불필요)
# ---------------------------------------------------------------------------
class RefBackend:
    """기준 명령(ref)을 그대로 돌려주는 가짜 LLM. 평가셋 정답 조건의 일관성 검사용."""
    name = "ref"

    def __init__(self, override: dict | None = None):
        self.current_item = None
        self.override = override or {}
        self.last_call_ms = 0.0
        self.last_server_retries = 0

    def complete(self, system, user):
        it = self.current_item
        cmd = self.override.get(it["id"], it["ref"])
        return json.dumps(cmd, ensure_ascii=False)


def selftest(base=None, items=None) -> bool:
    import scene as scene_mod
    from parser import Parser
    print("=" * 62)
    print("experiment selftest (API·GPU 불필요)")
    print("=" * 62)
    base = base or scene_mod.Scene.load("assets_resolved.json")
    items = items or load_items()
    fails = []

    def check(label, cond, extra=""):
        print(f"  {label:46s} -> {'PASS' if cond else 'FAIL'} {extra}")
        if not cond:
            fails.append(label)

    ids = [i["id"] for i in items]
    check("[1] id 중복 없음", len(ids) == len(set(ids)), f"({len(items)}문장)")
    dup = dev_overlap(items)
    check("[2] 개발 문장과 겹치지 않음", not dup, str(dup) if dup else "")

    bad_start = []
    for it in items:
        sc = make_start(base, it)
        v = Validator(sc.room)
        for o in sc.objects:
            if o["visible"]:
                r = v.check(sc, {"type": "translate", "object_id": o["id"], "axis": "x", "amount_m": 0.0})
                if not r.allowed:
                    bad_start.append(f"{it['id']}:{o['id']}")
    check("[3] 모든 시작 상태가 공간 검사를 통과", not bad_start, str(bad_start))

    not_ok = [it["id"] for it in items
              if not interp_ok(it, it["ref"], make_start(base, it).objects)]
    check("[4] 기준 명령은 해석 정답", not not_ok, str(not_ok))

    recs = run_once(items, base, Parser(RefBackend()), 1, gap_s=0, verbose=False)
    s, pending = score_run(recs, items, base, {})
    b, p = s["baseline"], s["proposed"]
    check("[5] 기준 명령에는 라벨 대기 없음", not pending)
    n_allow = sum(i["allowed"] for i in items)
    check("[6] 해석 정확도 100% (두 방식 동일)", b["interp"] == p["interp"] == (len(items), len(items)))
    check("[7] 제안: 허용 요청 전부 성공", p["success"] == (n_allow, n_allow), str(p["success"]))
    check("[8] 제안: 오거부 0", p["false_reject"][0] == 0, str(p["false_reject"]))
    check("[9] 제안: 미탐지 0 (사람 라벨과 검증기 일치)", p["missed"][0] == 0, str(p["missed"]))
    check("[10] 기본: 공간 위반 실행이 생긴다", b["silent_spatial"][0] > 0, str(b["silent_spatial"]))
    check("[11] 제안: 공간 위반 실행 0", p["silent_spatial"][0] == 0, str(p["silent_spatial"]))

    # 의미 오류: 의자 색만 원래대로 -> reset (위치까지 되돌림)
    it36 = next(i for i in items if i["utt"] == "의자 색만 원래대로 해줘")
    wrong = {it36["id"]: {"type": "reset", "object_id": "chair_01"}}
    recs2 = run_once([it36], base, Parser(RefBackend(wrong)), 1, gap_s=0, verbose=False)
    lab = {cmd_key(it36["id"], wrong[it36["id"]]): True}
    s2, pend2 = score_run(recs2, [it36], base, lab)
    check("[12] reset 오해석은 의미 오류로 집계", s2["baseline"]["silent_semantic"] == (1, 1)
          and s2["proposed"]["silent_semantic"] == (1, 1) and not pend2)

    # 라벨 대기: 구석 항목에서 중심을 벽 위에 둔 후보
    it7 = next(i for i in items if i["utt"] == "의자를 방 왼쪽 뒤 구석으로 옮겨줘")
    wall = {it7["id"]: {"type": "move_to", "object_id": "chair_01", "position": [-2.0, 0.0, -2.5]}}
    recs3 = run_once([it7], base, Parser(RefBackend(wall)), 1, gap_s=0, verbose=False)
    s3, pend3 = score_run(recs3, [it7], base, {})
    check("[13] 기준과 다른 후보는 라벨 대기로", len(pend3) == 1 and "벗어남" in pend3[0]["facts"],
          pend3[0]["facts"][:60] if pend3 else "")
    s3b, _ = score_run(recs3, [it7], base, {pend3[0]["key"]: False})
    check("[14] X 라벨 -> 기본은 공간 위반, 제안은 정상 차단",
          s3b["baseline"]["silent_spatial"] == (1, 1) and s3b["proposed"]["missed"] == (0, 1))

    print("\n" + ("ALL PASS" if not fails else f"FAIL: {fails}"))
    return not fails


if __name__ == "__main__":
    selftest()
