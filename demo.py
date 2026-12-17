# 시연용 대화형 데모 (Colab 에서 %run demo.py 실행 후, 셀마다 run("...") / accept())
import os, time, json, importlib
from google.colab import userdata
import scene as S, parser as P, pipeline as PL, alternatives as ALT
for m in (S, P, PL, ALT): importlib.reload(m)

be = P.GeminiBackend(api_key=userdata.get("GEMINI_API_KEY"), model="gemini-3.5-flash-lite")
ed = PL.Editor(S.Scene.load("assets_resolved.json"), P.Parser(be, max_retries=1), mode="proposed")
PL.show(ed.render_now("start"))
alt_cmd = None


def run(utt):
    """명령 하나 실행. 거부되면 대안을 보여준다."""
    global alt_cmd
    alt_cmd = None
    rec = ed.run(utt)
    if rec["command"] is not None:
        print("LLM 명령:", json.dumps(rec["command"], ensure_ascii=False))
    PL.show(rec)
    if rec["outcome"] == "rejected":
        res = ed.validator.check(ed.scene, rec["command"])
        a = ALT.propose(ed.scene, rec["command"], res, ed.validator)
        if a:
            alt_cmd = a["command"]
            print("\n" + a["message"])
            print("대안을 적용하려면 accept() 를 실행하세요")


def accept():
    """사용자가 대안을 고른다."""
    global alt_cmd
    if alt_cmd is None:
        print("적용할 대안이 없습니다")
        return
    ed.scene.apply(alt_cmd)
    alt_cmd = None
    ed.step += 1
    r2 = {"utt": "(대안 적용)", "mode": ed.mode, "outcome": "applied", "message": "대안 위치로 옮김"}
    t0 = time.perf_counter()
    ed._render(r2, "alt")
    r2["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    PL.show(r2)
