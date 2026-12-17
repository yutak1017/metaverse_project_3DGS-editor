"""figures.py — 보고서 그림·영상과 최종 시간 측정 (GPU 필요, llm_timing 만 GPU 불필요).

    llm_timing()           본실험 기록에서 LLM 호출 시간 분포와 응답률 (GPU 불필요)
    final_timing()         현재 장면(의자·화분·탁자 + 바닥·벽) 기준 단계별 시간
    compare_figure(id)     같은 LLM 후보를 기본/제안 방식에 넣은 결과를 나란히 (PNG)
    compare_video(ids)     위 비교 장면들을 이어 붙인 영상 (MP4, 정지 화면을 이어 붙임)
    orbit_video(...)       궤도 시점으로 방을 한 바퀴 도는 영상 (MP4)

비교 그림은 본실험 1회차(results_run1.json)에 기록된 **실제 LLM 출력**을 쓴다.
영상의 재생 FPS 는 편집으로 정한 값이며, 명령 응답 시간과는 무관하다.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import textwrap

import numpy as np

import commands as cmdlib
from validator import Validator

FONT_PATHS = ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
              "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
OUT_DIR = "figures"

# 비교 그림의 기본 방식 설명 (그림에 보이는 결과를 그대로 적는다)
BASELINE_CAPTION = {
    "E40": "의자가 오른쪽 벽 밖으로 나감",
    "E18": "탁자만 옮겨져 화분이 공중에 뜸",
    "E17": "높이만 내려 화분이 탁자 속에 박힘",
    "E14": "의자가 화분과 겹침",
}


# ---------------------------------------------------------------------------
# LLM 시간 (GPU 불필요)
# ---------------------------------------------------------------------------
def _pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(np.floor(k)), int(np.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def llm_timing(pattern: str = "results_run*.json") -> dict:
    """본실험 기록에서 LLM 호출 1회 시간(call)과 문장 처리 시간(parse, 재시도·대기 포함)."""
    import glob
    recs = []
    for p in sorted(glob.glob(pattern)):
        recs += json.load(open(p, encoding="utf-8"))
    ok = [r for r in recs if r.get("parse") == "ok"]
    call = [r["call_ms"] for r in ok if r.get("call_ms")]
    parse = [r["parse_ms"] for r in ok]
    retries = sum(1 for r in recs if r.get("server_retries"))
    out = {"requests": len(recs), "responded": len(ok),
           "response_rate": len(ok) / len(recs) if recs else float("nan"),
           "server_retry_requests": retries}
    for name, xs in (("call_ms", call), ("parse_ms", parse)):
        out[name] = {"median": _pct(xs, 50), "p90": _pct(xs, 90),
                     "min": min(xs) if xs else None, "max": max(xs) if xs else None, "n": len(xs)}
    print(f"요청 {out['requests']}건, 응답 {out['responded']}건 "
          f"(응답률 {100 * out['response_rate']:.1f}%), 서버 재시도가 있던 요청 {retries}건")
    for name, label in (("call_ms", "LLM 호출 1회"), ("parse_ms", "문장 해석 전체")):
        s = out[name]
        if not s["n"]:
            print(f"  {label:12s} 기록 없음")
            continue
        print(f"  {label:12s} 중앙값 {s['median']/1000:.2f}s  p90 {s['p90']/1000:.2f}s  "
              f"최소 {s['min']/1000:.2f}s  최대 {s['max']/1000:.2f}s  (n={s['n']})")
    return out


# ---------------------------------------------------------------------------
# 시간 측정 (GPU)
# ---------------------------------------------------------------------------
def final_timing(n: int = 30, out: str = "timing_final.json") -> dict:
    """현재 장면 기준 단계별 시간. 예열 측정 1회를 버리고 본 측정을 한다."""
    import measure
    measure.timing(n=5, prep="gpu")                       # 예열 (버림)
    r = measure.timing(n=n, prep="gpu", out=out)
    measure.print_timing(r)
    return r


# ---------------------------------------------------------------------------
# 렌더 도우미
# ---------------------------------------------------------------------------
def render_arr(sc, view="front", azim=25.0, elev=15.0, width=960, height=720) -> np.ndarray:
    import render as rnd
    eye, target = sc.camera(view, azim, elev)
    return rnd.render(sc.build(eye), eye=eye, target=target, width=width, height=height)


def _font(size):
    from PIL import ImageFont
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise RuntimeError("한글 글꼴이 없습니다. 셀에서 먼저: !apt-get -qq install -y fonts-nanum")


def _wrap(text, width):
    return "\n".join(textwrap.wrap(text, width=width)) or text


def compose(left, right, title, sub, cap_l, cap_r, color_r=(0, 110, 60)):
    """두 렌더를 나란히 놓고 제목·설명을 붙인 이미지 (uint8 배열)."""
    from PIL import Image, ImageDraw
    h, w = left.shape[:2]
    pad, head, foot = 24, 116, 92
    W, H = 2 * w + 3 * pad, head + h + foot
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(Image.fromarray(left), (pad, head))
    canvas.paste(Image.fromarray(right), (2 * pad + w, head))
    d = ImageDraw.Draw(canvas)
    d.text((pad, 18), title, font=_font(34), fill=(20, 20, 20))
    d.text((pad, 66), sub, font=_font(22), fill=(90, 90, 90))
    for x, cap, col in ((pad, cap_l, (170, 30, 30)), (2 * pad + w, cap_r, color_r)):
        d.rectangle([x, head, x + w - 1, head + h - 1], outline=(200, 200, 200), width=2)
        d.multiline_text((x, head + h + 14), _wrap(cap, 40), font=_font(22), fill=col, spacing=6)
    return np.asarray(canvas)


# ---------------------------------------------------------------------------
# 비교 그림
# ---------------------------------------------------------------------------
def case_states(item_id: str, run: int = 1, scene_path="assets_resolved.json"):
    """본실험 기록의 실제 후보로 (시작, 기본 결과, 제안 결과, 기록, 항목) 장면을 만든다."""
    import scene as scene_mod
    import experiment as ex
    items = {i["id"]: i for i in ex.load_items()}
    recs = {r["id"]: r for r in json.load(open(f"results_run{run}.json", encoding="utf-8"))}
    item, rec = items[item_id], recs[item_id]
    base = scene_mod.Scene.load(scene_path)
    start = ex.make_start(base, item)
    cmd = rec["cand"]
    b = copy.deepcopy(start)
    p = copy.deepcopy(start)
    if cmd and not cmdlib.is_deferral(cmd):
        try:
            b.apply(cmd)
        except cmdlib.CommandError:
            pass
        if Validator(start.room).check(start, cmd).allowed:
            p.apply(cmd)
    return start, b, p, rec, item


def compare_figure(item_id: str, run: int = 1, out_dir: str = OUT_DIR, view="front",
                   azim=25.0, elev=15.0) -> str:
    from PIL import Image
    start, b, p, rec, item = case_states(item_id, run)
    cmd = rec["cand"]
    left = render_arr(b, view, azim, elev)
    right = render_arr(p, view, azim, elev)
    po = rec["proposed"]
    what = BASELINE_CAPTION.get(item_id)
    cap_l = "기본 방식: 검사 없이 그대로 실행" + (f" — {what}" if what else "")
    if po["outcome"] == "rejected":
        cap_r = "제안 방식: 실행 전 거부 — " + po["message"]
    else:
        cap_r = f"제안 방식: {po['outcome']}"
    img = compose(left, right, f"“{item['utt']}”",
                  f"시작 상태: {item['start_name']}   ·   LLM 출력: {cmdlib.describe(cmd)}",
                  cap_l, cap_r)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"compare_{item_id}.png")
    Image.fromarray(img).save(path)
    return path


def start_figure(item_id: str, run: int = 1, out_dir: str = OUT_DIR) -> str:
    """비교 영상의 첫 화면: 명령 전 장면."""
    from PIL import Image
    start, _, _, rec, item = case_states(item_id, run)
    a = render_arr(start)
    img = compose(a, a, f"“{item['utt']}”", f"명령 전 · 시작 상태: {item['start_name']}",
                  "기본 방식 (검증 없음)", "제안 방식 (실행 전 검증)", color_r=(60, 60, 60))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"start_{item_id}.png")
    Image.fromarray(img).save(path)
    return path


# ---------------------------------------------------------------------------
# 영상
# ---------------------------------------------------------------------------
def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg 이 없습니다. !apt-get -qq install -y ffmpeg")
    return exe


def stills_to_mp4(paths_durations, out_path, fps=30):
    """(그림 경로, 보여줄 초) 목록을 이어 붙인 MP4."""
    lst = out_path + ".txt"
    with open(lst, "w") as f:
        for pth, sec in paths_durations:
            f.write(f"file '{os.path.abspath(pth)}'\nduration {sec}\n")
        f.write(f"file '{os.path.abspath(paths_durations[-1][0])}'\n")
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
           "-vf", f"fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", out_path]
    subprocess.run(cmd, check=True)
    os.remove(lst)
    return out_path


def compare_video(item_ids, run: int = 1, out_path: str = None, hold_start=2.0,
                  hold_result=4.5) -> str:
    """사례마다 '명령 전' -> '기본 vs 제안 결과' 순서로 보여준다."""
    out_path = out_path or os.path.join(OUT_DIR, "compare.mp4")
    seq = []
    for iid in item_ids:
        seq.append((start_figure(iid, run), hold_start))
        seq.append((compare_figure(iid, run), hold_result))
    return stills_to_mp4(seq, out_path)


def orbit_video(sc, out_path: str, frames: int = 120, elev: float = 22.0, fps: int = 24,
                width: int = 960, height: int = 720, title: str | None = None) -> str:
    """궤도 시점으로 한 바퀴. 카메라 쪽 벽은 자동으로 숨겨진다(scene.visible_walls)."""
    from PIL import Image, ImageDraw
    tmp = out_path + "_frames"
    os.makedirs(tmp, exist_ok=True)
    for k in range(frames):
        azim = 360.0 * k / frames
        img = Image.fromarray(render_arr(sc, "orbit", azim, elev, width, height))
        if title:
            ImageDraw.Draw(img).text((20, 16), title, font=_font(26), fill=(30, 30, 30))
        img.save(os.path.join(tmp, f"{k:04d}.png"))
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps),
           "-i", os.path.join(tmp, "%04d.png"), "-c:v", "libx264", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", out_path]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp)
    return out_path


# ---------------------------------------------------------------------------
# 대표 사례 다시점 점검 (보조 사례 분석)
# ---------------------------------------------------------------------------
VIEWS = (("정면", "front", 25.0, 15.0), ("위", "orbit", 0.0, 80.0), ("오른쪽 옆", "orbit", 90.0, 12.0))

# (항목, 무엇을 보려는지) — 본실험 1회차의 실제 후보를 기본 방식대로 적용한 장면
MULTIVIEW_CASES = [
    ("E40", "벽 밖 (라벨 X)"), ("E09", "벽에 0.2cm 닿음 (라벨 O)"),
    ("E17", "탁자 관통 26.6cm (라벨 X)"), ("E14", "화분과 7.6cm 겹침 (라벨 X)"),
    ("E12", "탁자와 0.2cm 접촉 (라벨 O)"), ("E18", "받침 상실 (라벨 X)"),
    ("E16", "정상 배치: 탁자 위 화분 (라벨 O)"),
]


def multiview_figure(item_id: str, note: str, run: int = 1, out_dir: str = OUT_DIR,
                     w: int = 640, h: int = 480) -> str:
    """한 사례의 '실제 적용된 장면'을 정면·위·옆에서 렌더해 한 장으로."""
    from PIL import Image, ImageDraw
    _, b, _, rec, item = case_states(item_id, run)
    cmd = rec["cand"]
    pad, head, foot = 16, 96, 40
    W, H = 3 * w + 4 * pad, head + h + foot
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((pad, 14), f"{item_id} “{item['utt']}” — {note}", font=_font(28), fill=(20, 20, 20))
    d.text((pad, 56), f"LLM 출력 그대로 적용: {cmdlib.describe(cmd)}", font=_font(20), fill=(90, 90, 90))
    for k, (name, view, az, el) in enumerate(VIEWS):
        x = pad + k * (w + pad)
        canvas.paste(Image.fromarray(render_arr(b, view, az, el, w, h)), (x, head))
        d.rectangle([x, head, x + w - 1, head + h - 1], outline=(200, 200, 200), width=2)
        d.text((x, head + h + 8), name, font=_font(20), fill=(60, 60, 60))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"multiview_{item_id}.png")
    canvas.save(path)
    return path


# ---------------------------------------------------------------------------
# 시연 영상 (실제 LLM 호출, 대안 제시 포함)
# ---------------------------------------------------------------------------
DEMO_UTTS = ["화분을 탁자 위에 올려줘", "탁자를 왼쪽으로 1미터 옮겨줘",
             "의자를 오른쪽으로 3미터 옮겨줘", "의자를 파란색으로 칠해줘", "의자를 문 앞으로 옮겨줘"]
_COLOR = {"applied": (0, 110, 60), "rejected": (170, 30, 30), "deferred": (150, 100, 0),
          "alt": (30, 80, 170)}
_NAME = {"applied": "적용", "rejected": "실행 전 거부", "deferred": "수행 보류"}


def _card(img: np.ndarray, title: str, sub: str, verdict: str, color, path: str) -> str:
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    W, H = im.size
    out = Image.new("RGB", (W, H + 160), (255, 255, 255))
    out.paste(im, (0, 160))
    d = ImageDraw.Draw(out)
    d.text((20, 14), title, font=_font(30), fill=(20, 20, 20))
    d.text((20, 62), sub, font=_font(20), fill=(90, 90, 90))
    d.multiline_text((20, 100), _wrap(verdict, 64), font=_font(20), fill=color, spacing=4)
    out.save(path)
    return path


def demo_video(parser, utts=DEMO_UTTS, out_path: str = None, accept_alt: bool = True,
               scene_path: str = "assets_resolved.json") -> tuple[str, list[dict]]:
    """제안 방식 시연: 문장마다 LLM 해석 -> 검증 -> (거부 시 대안) -> 렌더. 카드를 이어 MP4 로."""
    import time
    import scene as scene_mod
    import alternatives as alt
    out_path = out_path or os.path.join(OUT_DIR, "demo.mp4")
    cdir = os.path.join(OUT_DIR, "demo_cards")
    os.makedirs(cdir, exist_ok=True)
    sc = scene_mod.Scene.load(scene_path)
    v = Validator(sc.room)
    seq, log = [], []
    img = render_arr(sc)
    seq.append((_card(img, "제안 방식 시연 (실행 전 검증 + 대안 제시)", "시작 장면: 의자 · 화분 · 탁자",
                      "한국어 명령 → Gemini 해석 → 실행 전 검증 → 렌더", (60, 60, 60),
                      os.path.join(cdir, "00.png")), 3.0))
    for k, u in enumerate(utts, 1):
        t0 = time.perf_counter()
        r = parser.parse(u, sc.describe_for_llm())
        sec = time.perf_counter() - t0
        rec = {"utt": u, "llm_s": round(sec, 2), "cand": r.command if r.ok else None}
        if not r.ok:
            oc, msg = "deferred", f"응답 실패: {r.error}"
        elif cmdlib.is_deferral(r.command):
            oc, msg = "deferred", r.command["reason"]
        else:
            res = v.check(sc, r.command)
            if res.allowed:
                sc.apply(r.command)
                oc, msg = "applied", ""
                img = render_arr(sc)
            else:
                oc, msg = "rejected", res.reason()
                a = alt.propose(sc, r.command, res, v)
                rec["alternative"] = a["message"] if a else None
        rec["outcome"] = oc
        interp = cmdlib.describe(r.command) if r.ok else "-"
        verdict = f"판정: {_NAME[oc]}" + (f" — {msg}" if msg else "")
        seq.append((_card(img, f"입력: “{u}”", f"LLM 해석: {interp}   (LLM 응답 {sec:.1f}초)",
                          verdict, _COLOR[oc], os.path.join(cdir, f"{k:02d}.png")), 4.0))
        if rec.get("alternative") and accept_alt:
            sc.apply(a["command"])
            img = render_arr(sc)
            seq.append((_card(img, f"입력: “{u}”", "거부 후 대안 위치 제시 → 사용자가 선택해 적용",
                              a["message"], _COLOR["alt"], os.path.join(cdir, f"{k:02d}b.png")), 4.0))
        log.append(rec)
        print(f"  {u} -> {interp} [{_NAME[oc]}] {msg[:50]}"
              + (f" / {rec['alternative']}" if rec.get("alternative") else ""))
    return stills_to_mp4(seq, out_path), log


# ---------------------------------------------------------------------------
def selftest() -> bool:
    """GPU 없이: 기록에서 비교 장면 상태가 기대대로 만들어지는지, 합성이 되는지."""
    print("=" * 62)
    print("figures selftest (GPU 불필요)")
    print("=" * 62)
    fails = []
    for iid in ("E40", "E18", "E17", "E14"):
        try:
            start, b, p, rec, item = case_states(iid)
        except FileNotFoundError:
            print("  results_run1.json 이 없어 건너뜀")
            break
        changed_b = [o["id"] for o, s in zip(b.objects, start.objects) if o != s]
        changed_p = [o["id"] for o, s in zip(p.objects, start.objects) if o != s]
        ok = bool(changed_b) and not changed_p and rec["proposed"]["outcome"] == "rejected"
        print(f"  {iid} 기본 변경 {changed_b} / 제안 변경 {changed_p} -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(iid)
    try:
        dummy = np.full((60, 80, 3), 200, np.uint8)
        compose(dummy, dummy, "제목", "부제", "왼쪽", "오른쪽")
        print("  한글 합성 -> PASS")
    except RuntimeError as e:
        print(f"  한글 합성 -> FAIL ({e})")
        fails.append("font")
    print("\n" + ("ALL PASS" if not fails else f"FAIL: {fails}"))
    return not fails


if __name__ == "__main__":
    selftest()
