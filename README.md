# 장면 정보와 실행 전 검증을 활용한 한국어 3DGS 객체 편집 시스템

국민대학교 메타버스컴퓨팅 기말 대체 프로젝트 (추천 주제 1) · 20235271 김유탁

한국어 명령으로 3D Gaussian Splatting(3DGS) 장면의 객체를 이동·회전·크기·색 변경·삭제·복구하는 시스템입니다.
LLM(Gemini)이 명령을 JSON 조작 명령으로 바꾸고, **실행 전 공간 검증기**가 방 밖·바닥 아래·관통·받침 상실 같은
"조용한 오작동"을 실행 전에 막은 뒤 gsplat 으로 렌더합니다.

- 시연 영상: https://youtu.be/WPFNPCj7kNM
- 보고서: 제출한 보고서(논문 형식) 참고

## 파이프라인

```
한국어 명령 ─▶ 장면 정보(방 크기·벽·객체 위치·치수)와 함께 LLM ─▶ JSON 명령
            ─▶ 수행 보류(unsupported)?  ─ 예 ─▶ 이유 안내, 장면 불변
            ─▶ 실행 전 검증 6종 ─ 위반 ─▶ 거부 (+ 방 경계 초과면 대안 위치 제시)
                              └ 통과 ─▶ 가우시안에 변환 적용 ─▶ gsplat 렌더
```

검증 6종: 없는 물체, 삭제된 물체, 바닥 아래, 방 밖, 관통(5cm 초과 겹침), 받침 없음(공중에 뜸).

## 주요 결과 (50문장 × 3회, gemini-3.5-flash-lite)

| 항목 | 결과 |
| --- | --- |
| 공간 위반이 그대로 실행된 비율 | 기준 방식 23%(35/150) → 제안 방식 0% |
| 실행 불가 요청의 올바른 거부율 | 44% → 100% |
| 오거부 (벽에 붙이기, 0.05–0.55cm 반올림) | 6/88 (7%) |
| LLM 해석 정확도 | 95% (142/150), 장면 정보 제거 시 88% |
| 연속 편집 시나리오 (15단계 × 3회) | 단계 통과 80%, 전 단계 통과 시나리오 58% (7/12) |
| 시간 (T4, 가우시안 936,498개) | 프레임 110.5ms, 검증기 0.20ms, LLM 호출 중앙값 0.73s |

자세한 조건·한계·사후 분석은 보고서 4–5장에 있습니다.

## 실행 환경

- Google Colab, T4 GPU
- `pip install plyfile "google-genai>=1.51" gsplat==1.5.3` (gsplat CUDA 확장은 세션마다 첫 렌더 때 약 15분 컴파일)
- Gemini API 키: Colab 왼쪽 🔑 **보안 비밀**에 `GEMINI_API_KEY` 로 등록 (코드에는 키가 없습니다)

## 실행 방법

이 저장소의 파일을 모두 구글 드라이브 `MyDrive/metaverse` 폴더에 올린 뒤, Colab 에서:

```python
!pip -q install plyfile "google-genai>=1.51" gsplat==1.5.3
from google.colab import drive
drive.mount('/content/drive')
import os, sys
WORK = '/content/drive/MyDrive/metaverse'
os.chdir(WORK); sys.path.insert(0, WORK)
```

**1. 자체 점검 (GPU·API 불필요)**
```python
!python gs_ops.py selftest
import experiment as ex, alternatives as alt, scenarios as scn
ex.selftest(); alt.selftest(); scn.selftest()
```

**2. 시연 (GPU 필요)** — 영상과 같은 방식
```python
%run demo.py
run("의자를 오른쪽으로 3미터 옮겨줘")   # 거부 + 대안 제시
accept()                                # 사용자가 대안 선택
run("화분을 탁자 위에 올려줘")
```

**3. 저장된 결과로 표 다시 만들기 (API 호출 없음)**
```python
import scene, experiment as ex, ablation as ab, wall_tol as wt, scenarios as scn, glob, json
base, items = scene.Scene.load("assets_resolved.json"), ex.load_items()
ex.report(ex.load_runs(), items, base)          # 본실험 (4.3절)
ab.compare(base, items)                          # 장면 정보 제거 (4.4절)
wt.compare()                                     # 벽 허용 오차 1cm 사후 비교
scn.summary([json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob("scenario_run*.json"))])  # 4.5절
```

**4. 실험 다시 돌리기 (API 호출 50회/반복)**
```python
from parser import Parser, GeminiBackend
from google.colab import userdata
os.environ['GEMINI_API_KEY'] = userdata.get('GEMINI_API_KEY')
parser = Parser(GeminiBackend(model="gemini-3.5-flash-lite"))
ex.run_once(items, base, parser, run_idx=4)      # results_run4.json 생성
```

## 파일 구성

| 파일 | 내용 |
| --- | --- |
| `gs_ops.py` | PLY 읽기·쓰기, 가우시안 변환(이동·회전·배율·SH 회전·색) |
| `build_room.py` | 에셋 정규화(치수·접지·중심) → `assets_resolved.json` |
| `scene.py` | 장면 상태, 명령 적용·되돌리기, LLM 용 장면 설명 |
| `commands.py` | JSON 명령 스키마(9종)와 구조 검사 |
| `parser.py` | LLM 프롬프트, Gemini 호출·재시도, JSON 파싱 |
| `validator.py` | 실행 전 공간 검증 6종 (AABB 기반) |
| `pipeline.py` | 해석 → 보류/검증 → 적용 → 렌더 편집기 |
| `render.py` | gsplat 렌더 |
| `alternatives.py` | 방 경계 초과 거부 시 대안 위치 생성·재검증 |
| `demo.py` | 시연용 대화형 데모 (`run`, `accept`) |
| `experiment.py` | 평가셋 실행·채점·라벨 처리 |
| `ablation.py` | 장면 정보 제거 실험 |
| `wall_tol.py` | 벽 허용 오차 1cm 사후 비교 |
| `scenarios.py` | 연속 편집 시나리오 S1–S4 |
| `measure.py` | 조작 정밀성·구간별 시간 측정 |
| `figures.py` | 비교 그림·다시점 그림·영상 생성 |
| `warmup.py` | gsplat 컴파일을 미리 돌리는 스크립트 |
| `eval_set.json` | 평가셋 50문장 (시작 상태·정답 조건·허용 라벨) |
| `assets.json`, `assets_resolved.json` | 에셋 카탈로그 / 정규화 결과 |
| `chair.ply`, `flower.ply`, `table.ply` | TRELLIS 로 만든 3DGS 에셋 |
| `results_run*.json` | 본실험 3회 결과 |
| `results_noscene_run*.json` | 장면 정보 제거 실험 3회 결과 |
| `scenario_run*.json` | 연속 편집 시나리오 3회 결과 |
| `cand_labels.csv` | 사람이 확인한 후보 명령 라벨 |
| `timing_final.json`, `precision.json` | 시간·정밀성 측정값 |
| `dev_run_*.json` | 개발 중 실행 기록 (평가셋과 별도) |
| `figures/` | 보고서 그림과 영상 재료 |
| `metaverse_project.ipynb` | 실제 실행한 Colab 노트북 |

## 한계

- 장면 1개, 물체 3개, 평가 문장 50개의 작은 규모입니다.
- 물체는 처음부터 분리된 에셋을 쓰므로, 한 장면에서 객체를 분할하는 문제는 다루지 않았습니다.
- 충돌은 AABB 로 판정해 보수적이며(빈 공간도 찬 것으로 봄), 방 경계 허용 오차가 0 이라 벽에 붙이기 요청 일부를 오거부합니다.
- 삭제된 물체 되살리기는 프롬프트 설명 부족으로 실패했습니다.
