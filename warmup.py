"""warmup.py — gsplat CUDA 컴파일을 뒤에서 미리 돌린다.

Colab 에서 이 파일을 별도 프로세스로 실행해두면, 컴파일(약 14분)이 도는 동안
노트북 셀을 계속 쓸 수 있다. 끝나면 warmup.log 마지막 줄에 DONE 이 찍힌다.
같은 세션에서는 컴파일 결과가 TORCH_EXTENSIONS_DIR 에 남아 다시 쓰인다.
"""
import os
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
sys.path.insert(0, here)

t0 = time.time()
print("START", flush=True)
import scene  # noqa: E402

s = scene.Scene.load("assets_resolved.json")
os.makedirs("frames", exist_ok=True)
info = s.render("frames/warmup.png")
print(f"DONE {time.time() - t0:.0f}s  render={info}", flush=True)
