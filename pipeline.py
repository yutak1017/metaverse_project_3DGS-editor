"""pipeline.py — 한국어 문장 하나를 화면 갱신까지 (11/20 목표)

    한국어 문장
      -> parser.py      LLM 해석 (재시도·대기 포함)
      -> [제안 방식만] validator.py   실행 전 공간 검증
      -> scene.py       상태 적용
      -> render.py      렌더 -> PNG

mode="proposed"  검증기 사용 (제안 방식)
mode="baseline"  검증기 없음 (기본 방식). 구조 검사는 두 방식 모두 한다.

결과 분류 (outcome)
  applied       장면에 적용됨
  deferred      LLM 이 수행 보류(unsupported). 두 방식 모두 장면 불변
  rejected      검증기가 거부 (제안 방식만)
  exec_error    적용 단계에서 오류 (예: 기본 방식에서 없는 id)
  parse_failed  JSON·구조 검사를 재시도 후에도 통과 못 함
  no_response   서버 오류로 끝내 응답 없음 (해석 오류로 세지 않음)

시간 (ms)
  parse     문장 입력 ~ 명령 dict (서버 재시도·대기 포함)
  call      성공한 LLM 호출 1회
  validate  검증기
  apply     상태 적용
  build     장면 조립 (변환·병합)
  raster    렌더 (CPU 전처리 + GPU 전송 + 래스터화 + GPU->CPU)
  save      PNG 저장
  total     입력 ~ 화면 갱신(PNG 저장 완료)
"""

from __future__ import annotations

import os
import time
from typing import Optional

import commands as cmdlib
from commands import CommandError
from validator import Validator

MODES = ("proposed", "baseline")


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


class Editor:
    def __init__(self, scene, parser, mode: str = "proposed", render: bool = True,
                 out_dir: str = "frames", width: int = 1000, height: int = 750,
                 validator: Optional[Validator] = None):
        if mode not in MODES:
            raise ValueError(f"mode 는 {MODES} 중 하나")
        self.scene, self.parser, self.mode = scene, parser, mode
        self.render_enabled = render
        self.out_dir, self.width, self.height = out_dir, width, height
        self.validator = validator or Validator(scene.room)
        self.step = 0
        if render:
            os.makedirs(out_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    def _render(self, rec: dict, tag: str) -> None:
        import render as rnd
        eye, target = self.scene.camera()
        t = time.perf_counter(); g = self.scene.build(eye); rec["build_ms"] = _ms(t)
        t = time.perf_counter()
        img = rnd.render(g, eye=eye, target=target, width=self.width, height=self.height)
        rec["raster_ms"] = _ms(t)
        path = os.path.join(self.out_dir, f"{self.step:03d}_{self.mode}_{tag}.png")
        t = time.perf_counter(); rnd.save_png(img, path); rec["save_ms"] = _ms(t)
        rec["image"] = path
        rec["gaussians"] = int(g.count)

    def render_now(self, tag: str = "view") -> dict:
        """명령 없이 현재 장면만 렌더 (초기 화면, 워밍업용)."""
        rec = {"utt": None, "mode": self.mode}
        t0 = time.perf_counter()
        self._render(rec, tag)
        rec["total_ms"] = _ms(t0)
        return rec

    # -----------------------------------------------------------------------
    def run(self, utterance: str) -> dict:
        self.step += 1
        t0 = time.perf_counter()
        rec = {"step": self.step, "utt": utterance, "mode": self.mode,
               "command": None, "outcome": None, "message": "",
               "codes": [], "baseline_outcome": None}

        # 1. LLM 해석
        r = self.parser.parse(utterance, self.scene.describe_for_llm())
        be = self.parser.backend
        rec["parse_ms"] = round(r.elapsed_ms, 2)
        rec["call_ms"] = round(getattr(be, "last_call_ms", 0.0), 2) if r.ok else None
        rec["server_retries"] = getattr(be, "last_server_retries", 0)
        rec["parse_attempts"] = r.n_attempts
        if not r.ok:
            rec["outcome"] = "no_response" if r.error_code == "BACKEND_ERROR" else "parse_failed"
            rec["message"] = r.error or ""
            rec["total_ms"] = _ms(t0)
            return rec
        cmd = r.command
        rec["command"] = cmd

        # 2. 수행 보류 — 두 방식 모두 장면 불변
        if cmdlib.is_deferral(cmd):
            rec["outcome"], rec["message"] = "deferred", cmd["reason"]
            rec["total_ms"] = _ms(t0)
            return rec

        # 3. 검증 (제안 방식만)
        if self.mode == "proposed":
            t = time.perf_counter()
            res = self.validator.check(self.scene, cmd)
            rec["validate_ms"] = _ms(t)
            if not res.allowed:
                rec["outcome"] = "rejected"
                rec["message"] = res.reason()
                rec["codes"] = res.codes
                rec["baseline_outcome"] = ("error" if res.only_baseline_errors()
                                           else "silent_wrong")
                rec["total_ms"] = _ms(t0)
                return rec

        # 4. 적용
        t = time.perf_counter()
        try:
            entry = self.scene.apply(cmd)
        except CommandError as e:
            rec["apply_ms"] = _ms(t)
            rec["outcome"], rec["message"], rec["codes"] = "exec_error", e.message, [e.code]
            rec["total_ms"] = _ms(t0)
            return rec
        rec["apply_ms"] = _ms(t)
        rec["outcome"], rec["message"] = "applied", entry["message"]

        # 5. 렌더
        if self.render_enabled:
            self._render(rec, "after")
        rec["total_ms"] = _ms(t0)
        return rec

    def undo(self) -> dict:
        ok = self.scene.undo()
        rec = {"utt": "(되돌리기)", "mode": self.mode,
               "outcome": "applied" if ok else "exec_error",
               "message": "되돌림" if ok else "되돌릴 것이 없음"}
        if ok and self.render_enabled:
            self.step += 1
            t0 = time.perf_counter(); self._render(rec, "undo"); rec["total_ms"] = _ms(t0)
        return rec


# ---------------------------------------------------------------------------
LABEL = {"applied": "적용", "deferred": "보류", "rejected": "거부",
         "exec_error": "실행오류", "parse_failed": "파싱실패", "no_response": "응답없음"}


def summary_line(rec: dict) -> str:
    out = LABEL.get(rec.get("outcome"), rec.get("outcome"))
    t = [f"전체 {rec['total_ms']/1000:.2f}s"] if rec.get("total_ms") is not None else []
    for k, name in (("parse_ms", "LLM"), ("validate_ms", "검증"), ("apply_ms", "적용"),
                    ("build_ms", "조립"), ("raster_ms", "렌더"), ("save_ms", "저장")):
        if rec.get(k) is not None:
            v = rec[k]
            t.append(f"{name} {v/1000:.2f}s" if v >= 100 else f"{name} {v:.1f}ms")
    return f"[{out}] {rec.get('message','')}\n      " + " | ".join(t)


def show(rec: dict) -> None:
    """한 줄 요약을 찍고, 그림이 있으면 노트북에 보여준다."""
    print(f"> {rec.get('utt')}  ({rec.get('mode')})")
    print("  " + summary_line(rec))
    if rec.get("image"):
        try:
            from IPython.display import Image, display
            display(Image(filename=rec["image"], width=600))
        except Exception:
            print(f"  그림: {rec['image']}")


# ---------------------------------------------------------------------------
def selftest() -> bool:
    """GPU·API 키 없이: 렌더를 끄고 Mock 으로 흐름과 분류만 검사."""
    import scene as scene_mod
    from parser import Parser, MockBackend

    print("=" * 62)
    print("pipeline selftest (렌더 끔, Mock 백엔드)")
    print("=" * 62)
    failures = []

    def check(label, cond, extra=""):
        print(f"  {label:44s} -> {'PASS' if cond else 'FAIL'} {extra}")
        if not cond:
            failures.append(label)

    def ed(mode):
        return Editor(scene_mod._fake_scene(), Parser(MockBackend()), mode=mode, render=False)

    print("\n[1] 제안 방식")
    e = ed("proposed")
    r = e.run("의자를 오른쪽으로 0.5미터 옮겨줘")
    check("정상 명령 -> applied", r["outcome"] == "applied"
          and e.scene.get("chair_01")["position"][0] == -0.2)
    r = e.run("의자를 오른쪽으로 9미터 옮겨줘")
    check("방 밖 -> rejected / silent_wrong", r["outcome"] == "rejected"
          and "OUT_OF_ROOM" in r["codes"] and r["baseline_outcome"] == "silent_wrong")
    check("거부 후 장면 불변", e.scene.get("chair_01")["position"][0] == -0.2)
    r = e.run("의자를 창가로 옮겨줘")
    check("없는 위치 -> deferred", r["outcome"] == "deferred")
    r = e.run("desk_01 을 오른쪽으로")
    check("지어낸 id -> rejected / error", r["outcome"] == "rejected"
          and r["codes"] == ["UNKNOWN_OBJECT"] and r["baseline_outcome"] == "error")

    print("\n[2] 기본 방식 (검증 없음)")
    b = ed("baseline")
    r = b.run("의자를 오른쪽으로 9미터 옮겨줘")
    x = b.scene.get("chair_01")["position"][0]
    check("방 밖 -> applied (조용한 오작동)", r["outcome"] == "applied" and abs(x - 8.3) < 1e-9,
          f"x={x}")
    r = b.run("desk_01 을 오른쪽으로")
    check("지어낸 id -> exec_error", r["outcome"] == "exec_error"
          and r["codes"] == ["UNKNOWN_OBJECT"])
    r = b.run("의자를 창가로 옮겨줘")
    check("없는 위치 -> deferred (두 방식 동일)", r["outcome"] == "deferred")

    print("\n[3] 실패 분류")
    class Boom:
        name = "boom"
        def complete(self, s, u): raise RuntimeError("503 UNAVAILABLE")
    class Junk:
        name = "junk"
        def complete(self, s, u): return "몰라요"
    r = Editor(scene_mod._fake_scene(), Parser(Boom()), render=False).run("의자 삭제")
    check("서버 오류 -> no_response", r["outcome"] == "no_response")
    r = Editor(scene_mod._fake_scene(), Parser(Junk()), render=False).run("의자 삭제")
    check("JSON 아님 -> parse_failed", r["outcome"] == "parse_failed")

    print("\n[4] 시간 기록과 되돌리기")
    e = ed("proposed")
    r = e.run("화분 90도 돌려줘")
    check("parse/validate/apply/total 기록", all(r.get(k) is not None for k in
          ("parse_ms", "validate_ms", "apply_ms", "total_ms")))
    u = e.undo()
    check("되돌리기", u["outcome"] == "applied" and e.scene.get("plant_01")["rotation_y"] == 0.0)
    print("  " + summary_line(r).replace("\n", "\n  "))

    print("\n" + "=" * 62)
    print(f"FAIL: {failures}" if failures else "ALL PASS — pipeline.py 정상")
    print("=" * 62)
    return not failures


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        raise SystemExit(0 if selftest() else 1)
    print(__doc__)
    print("사용법:  python pipeline.py selftest")
