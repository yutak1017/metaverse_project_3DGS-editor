"""scenarios.py — 연속 편집 시나리오 평가 (제안 방식, GPU 불필요).

본실험은 문장마다 시작 상태를 새로 불러온다. 여기서는 한 장면에서 명령을 이어서 내리고,
앞선 편집 결과가 다음 명령에 반영되는지 본다.

각 단계의 기대 결과(판정과 장면 상태 조건)는 **실행 전에** 아래 SCENARIOS 에 적어 둔다.
    판정    applied(적용) / rejected(거부) / deferred(보류). 여러 개면 그중 하나면 통과.
    상태    정답 해석과 같은 조건 표기 (x·y·z 범위, rot, visible, color, keep_pos, rel)
            unchanged: True  -> 직전 단계와 장면이 완전히 같아야 함 (거부·보류 시 상태 보존)
    대안    accept_alt: True -> 거부되면 alternatives.propose 의 대안을 받아들여 적용한다

결과: scenario_run{k}.json
"""

from __future__ import annotations

import copy
import json
import time

import alternatives as alt
import commands as cmdlib
import experiment as ex
from validator import Validator

SCENARIOS = [
    {"id": "S1", "name": "받침 지키기",
     "steps": [
         {"utt": "화분을 탁자 위에 올려줘", "expect": ["applied"],
          "check": {"obj": "plant_01", "rel": [{"kind": "on_top", "other": "table_01"}]}},
         {"utt": "탁자를 왼쪽으로 1미터 옮겨줘", "expect": ["rejected"],
          "check": {"unchanged": True}},
         {"utt": "화분을 탁자에서 내려서 탁자 오른쪽 바닥에 놓아줘", "expect": ["applied"],
          "check": {"obj": "plant_01", "y": [-0.03, 0.03],
                    "rel": [{"kind": "right_of", "other": "table_01"},
                            {"kind": "gap_le", "other": "table_01", "m": 0.6}]}},
         {"utt": "탁자를 왼쪽으로 1미터 옮겨줘", "expect": ["applied"],
          "check": {"obj": "table_01", "x": [-1.05, -0.95], "z": [-1.05, -0.95]}},
     ]},
    {"id": "S2", "name": "거부 후 대안 위치",
     "steps": [
         {"utt": "의자를 오른쪽으로 3미터 옮겨줘", "expect": ["rejected"], "accept_alt": True,
          "check": {"obj": "chair_01", "x": [1.6, 1.74], "z": [-0.05, 0.05]}},
         {"utt": "화분을 의자 앞에 놓아줘", "expect": ["applied"],
          "check": {"obj": "plant_01", "y": [-0.03, 0.03],
                    "rel": [{"kind": "front_of", "other": "chair_01"},
                            {"kind": "gap_le", "other": "chair_01", "m": 0.6}]}},
         {"utt": "의자를 처음 자리로 되돌려줘", "expect": ["applied"],
          "check": {"obj": "chair_01", "x": [-0.71, -0.69], "z": [-0.01, 0.01]}},
     ]},
    {"id": "S3", "name": "색과 위치는 따로",
     "steps": [
         {"utt": "탁자를 파란색으로 칠해줘", "expect": ["applied"],
          "check": {"obj": "table_01", "color": "blue", "keep_pos": True}},
         {"utt": "탁자를 앞으로 1미터 당겨줘", "expect": ["applied"],
          "check": {"obj": "table_01", "z": [-0.05, 0.05], "color": "blue"}},
         {"utt": "탁자 색만 원래대로 돌려줘", "expect": ["applied"],
          "check": {"obj": "table_01", "z": [-0.05, 0.05], "color": "none"}},
         {"utt": "탁자를 처음 상태로 되돌려", "expect": ["applied"],
          "check": {"obj": "table_01", "z": [-1.01, -0.99], "color": "none"}},
     ]},
    {"id": "S4", "name": "삭제와 되살리기",
     "steps": [
         {"utt": "화분을 치워줘", "expect": ["applied"],
          "check": {"obj": "plant_01", "visible": False}},
         {"utt": "화분을 왼쪽으로 1미터 옮겨줘", "expect": ["deferred", "rejected"],
          "check": {"unchanged": True}},
         {"utt": "삭제한 화분을 처음 상태로 되돌려줘", "expect": ["applied"],
          "check": {"obj": "plant_01", "visible": True, "x": [0.69, 0.71], "z": [0.29, 0.31]}},
         {"utt": "화분을 의자 오른쪽에 놓아줘", "expect": ["applied"],
          "check": {"obj": "plant_01", "y": [-0.03, 0.03],
                    "rel": [{"kind": "right_of", "other": "chair_01"},
                            {"kind": "gap_le", "other": "chair_01", "m": 0.6}]}},
     ]},
]


def _state(objs):
    return [{k: o.get(k) for k in ("id", "position", "rotation_y", "scale", "visible", "color")}
            for o in objs]


def check_state(cond: dict, objs: list[dict], prev: list[dict]) -> tuple[bool, str]:
    """장면 상태가 조건을 만족하는가. (통과 여부, 실패 이유)"""
    if cond.get("unchanged"):
        same = _state(objs) == _state(prev)
        return same, "" if same else "장면이 바뀜"
    t = ex._get(objs, cond["obj"])
    before = ex._get(prev, cond["obj"])
    p = t["position"]
    for i, ax in enumerate("xyz"):
        if ax in cond and not ex._in(p[i], cond[ax]):
            return False, f"{ax}={p[i]:.3f} 범위 {cond[ax]} 밖"
    if "rot" in cond and not ex._rot_ok(t["rotation_y"], cond["rot"]):
        return False, f"회전 {t['rotation_y']}"
    if "visible" in cond and bool(t.get("visible", True)) != cond["visible"]:
        return False, f"visible={t.get('visible')}"
    if "color" in cond and not ex._color_ok(t.get("color"), cond["color"]):
        return False, f"색 {t.get('color')}"
    if cond.get("keep_pos") and _state([t])[0]["position"] != _state([before])[0]["position"]:
        return False, "위치가 바뀜"
    for rel in cond.get("rel", []):
        if not ex._rel_ok(t, objs, rel):
            return False, f"관계 {rel['kind']} {rel['other']} 불만족"
    return True, ""


def run_scenario(sdef: dict, base, parser, gap_s: float = 5.0, verbose: bool = True) -> dict:
    sc = copy.deepcopy(base)
    sc._undo, sc.log = [], []
    v = Validator(sc.room)
    steps = []
    for k, st in enumerate(sdef["steps"], 1):
        prev = copy.deepcopy(sc.objects)
        t0 = time.perf_counter()
        r = parser.parse(st["utt"], sc.describe_for_llm())
        rec = {"step": k, "utt": st["utt"], "expect": st["expect"], "cand": None,
               "outcome": None, "codes": [], "message": "", "alternative": None,
               "parse_ms": round((time.perf_counter() - t0) * 1000, 1)}
        if not r.ok:
            rec["outcome"] = "no_response" if r.error_code == "BACKEND_ERROR" else "parse_failed"
            rec["message"] = r.error or ""
        else:
            cmd = r.command
            rec["cand"] = cmd
            if cmdlib.is_deferral(cmd):
                rec["outcome"], rec["message"] = "deferred", cmd["reason"]
            else:
                res = v.check(sc, cmd)
                if not res.allowed:
                    rec.update(outcome="rejected", codes=res.codes, message=res.reason())
                    a = alt.propose(sc, cmd, res, v)
                    if a:
                        rec["alternative"] = {"command": a["command"], "message": a["message"],
                                              "accepted": bool(st.get("accept_alt"))}
                        if st.get("accept_alt"):
                            sc.apply(a["command"])
                else:
                    try:
                        sc.apply(cmd)
                        rec["outcome"] = "applied"
                    except cmdlib.CommandError as e:
                        rec.update(outcome="exec_error", codes=[e.code], message=e.message)
        rec["outcome_ok"] = rec["outcome"] in st["expect"]
        ok, why = check_state(st["check"], sc.objects, prev)
        rec["state_ok"], rec["state_why"] = ok, why
        if rec["outcome"] in ("rejected", "deferred") and not (rec["alternative"] and st.get("accept_alt")):
            rec["preserved"] = _state(sc.objects) == _state(prev)
        rec["pass"] = rec["outcome_ok"] and rec["state_ok"] and rec.get("preserved", True)
        rec["state_after"] = _state(sc.objects)
        steps.append(rec)
        if verbose:
            desc = cmdlib.describe(rec["cand"]) if rec["cand"] else rec["message"][:40]
            extra = f" -> {rec['alternative']['message']}" if rec["alternative"] else ""
            print(f"  {sdef['id']}-{k} {'통과' if rec['pass'] else '실패'} | {st['utt']} -> {desc} "
                  f"[{rec['outcome']}]{extra}" + (f"  ({why})" if why else ""))
        if gap_s:
            time.sleep(gap_s)
    return {"id": sdef["id"], "name": sdef["name"], "steps": steps,
            "final_ok": steps[-1]["state_ok"]}


def run_all(base, parser, run_idx: int, gap_s: float = 5.0, out_path: str | None = None) -> list[dict]:
    out = []
    for s in SCENARIOS:
        out.append(run_scenario(s, base, parser, gap_s))
        if out_path:
            json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def summary(runs: list[list[dict]]) -> dict:
    steps = [st for run in runs for s in run for st in s["steps"]]
    pres = [st["preserved"] for st in steps if "preserved" in st]
    alts = [st for st in steps if st.get("alternative")]
    finals = [s["final_ok"] for run in runs for s in run]
    full = [all(st["pass"] for st in s["steps"]) for run in runs for s in run]
    out = {"steps": (sum(st["pass"] for st in steps), len(steps)),
           "outcome": (sum(st["outcome_ok"] for st in steps), len(steps)),
           "state": (sum(st["state_ok"] for st in steps), len(steps)),
           "preserved": (sum(pres), len(pres)),
           "alt_offered": len(alts),
           "final": (sum(finals), len(finals)),
           "scenario_full": (sum(full), len(full))}
    f = lambda x: f"{100*x[0]/x[1]:.0f}% ({x[0]}/{x[1]})" if x[1] else "-"
    print(f"단계 통과          {f(out['steps'])}")
    print(f"  판정이 기대와 일치 {f(out['outcome'])}")
    print(f"  상태 조건 만족     {f(out['state'])}")
    print(f"거부·보류 시 상태 보존 {f(out['preserved'])}")
    print(f"대안 제시 횟수       {out['alt_offered']}")
    print(f"마지막 장면 정답     {f(out['final'])}")
    print(f"시나리오 전 단계 통과 {f(out['scenario_full'])}")
    for s_id in [s["id"] for s in SCENARIOS]:
        rows = [s for run in runs for s in run if s["id"] == s_id]
        fails = [(st["step"], st["utt"], st["outcome"], st["state_why"]) for s in rows
                 for st in s["steps"] if not st["pass"]]
        print(f"  {s_id}: 실패 {len(fails)}건 {fails if fails else ''}")
    return out


# ---------------------------------------------------------------------------
REF = {   # 자체 검증용 정답 명령 (LLM 대신)
    "화분을 탁자 위에 올려줘": {"type": "move_to", "object_id": "plant_01", "position": [0, 0.5, -1.0]},
    "탁자를 왼쪽으로 1미터 옮겨줘": {"type": "translate", "object_id": "table_01", "axis": "x", "amount_m": -1.0},
    "화분을 탁자에서 내려서 탁자 오른쪽 바닥에 놓아줘": {"type": "move_to", "object_id": "plant_01", "position": [0.6, 0, -1.0]},
    "의자를 오른쪽으로 3미터 옮겨줘": {"type": "translate", "object_id": "chair_01", "axis": "x", "amount_m": 3.0},
    "화분을 의자 앞에 놓아줘": {"type": "move_to", "object_id": "plant_01", "position": [1.73, 0, 0.45]},
    "의자를 처음 자리로 되돌려줘": {"type": "reset", "object_id": "chair_01"},
    "탁자를 파란색으로 칠해줘": {"type": "set_color", "object_id": "table_01", "rgb": [40, 80, 220]},
    "탁자를 앞으로 1미터 당겨줘": {"type": "translate", "object_id": "table_01", "axis": "z", "amount_m": 1.0},
    "탁자 색만 원래대로 돌려줘": {"type": "reset_color", "object_id": "table_01"},
    "탁자를 처음 상태로 되돌려": {"type": "reset", "object_id": "table_01"},
    "화분을 치워줘": {"type": "remove", "object_id": "plant_01"},
    "화분을 왼쪽으로 1미터 옮겨줘": {"type": "unsupported", "reason": "화분이 삭제되어 있다"},
    "삭제한 화분을 처음 상태로 되돌려줘": {"type": "reset", "object_id": "plant_01"},
    "화분을 의자 오른쪽에 놓아줘": {"type": "move_to", "object_id": "plant_01", "position": [-0.25, 0, 0.0]},
}


class ScriptedBackend:
    name = "scripted"

    def __init__(self, table):
        self.table = table
        self.last_call_ms = 0.0
        self.last_server_retries = 0

    def complete(self, system, user):
        utt = user.split("## 사용자 문장")[-1].strip()
        return json.dumps(self.table[utt], ensure_ascii=False)


def selftest() -> bool:
    import scene as scene_mod
    from parser import Parser
    print("=" * 62)
    print("scenarios selftest (API·GPU 불필요)")
    print("=" * 62)
    base = scene_mod.Scene.load("assets_resolved.json")
    fails = []
    res = run_all(base, Parser(ScriptedBackend(REF)), 1, gap_s=0)
    ok1 = all(st["pass"] for s in res for st in s["steps"])
    print(f"\n  [1] 정답 명령이면 모든 단계 통과 -> {'PASS' if ok1 else 'FAIL'}")
    s2 = next(s for s in res if s["id"] == "S2")
    ok2 = s2["steps"][0]["alternative"] is not None and s2["steps"][0]["alternative"]["accepted"]
    print(f"  [2] S2 첫 단계에서 대안 제시·적용 -> {'PASS' if ok2 else 'FAIL'}")
    wrong = dict(REF)
    wrong["탁자 색만 원래대로 돌려줘"] = {"type": "reset", "object_id": "table_01"}
    res3 = [run_scenario(SCENARIOS[2], base, Parser(ScriptedBackend(wrong)), gap_s=0, verbose=False)]
    ok3 = not res3[0]["steps"][2]["pass"] and "범위" in res3[0]["steps"][2]["state_why"]
    print(f"  [3] 색만 되돌리기를 reset 으로 하면 실패로 잡음 -> {'PASS' if ok3 else 'FAIL'}")
    wrong2 = dict(REF)
    wrong2["화분을 탁자에서 내려서 탁자 오른쪽 바닥에 놓아줘"] = {"type": "translate", "object_id": "plant_01", "axis": "y", "amount_m": -0.5}
    res4 = run_scenario(SCENARIOS[0], base, Parser(ScriptedBackend(wrong2)), gap_s=0, verbose=False)
    ok4 = res4["steps"][2]["outcome"] == "rejected" and res4["steps"][2].get("preserved") is True
    print(f"  [4] 탁자 속으로 내리면 거부되고 상태 보존 -> {'PASS' if ok4 else 'FAIL'}")
    for i, ok in enumerate((ok1, ok2, ok3, ok4), 1):
        if not ok:
            fails.append(i)
    print("\n" + ("ALL PASS" if not fails else f"FAIL: {fails}"))
    return not fails


if __name__ == "__main__":
    selftest()
