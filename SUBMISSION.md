> 이 문서는 오프라인 제출 ZIP의 실행 안내입니다. GitHub에서 복제했다면 [저장소 설치 안내](README.md)에 따라 데이터와 가중치를 먼저 받으세요.

# A0912 양팔로 두 부품을 동시에 끼우기

[29초 성공·실패 비교 영상](results/fit/comparison.mp4) · [영상과 시험별 결과 보기](results/fit/review.html) · [결과 보고서](REPORT.md) · [아키텍처와 데이터 흐름](ARCHITECTURE.md) · [기본 시험 PDF](results/fit/report.pdf)

V자 기둥에 장착한 A0912 두 대가 Robotiq 2F-85로 큐브 두 개를 집어 각자 같은 색 소켓에 끼운다. 지구 중력의 MuJoCo에서 수행하는 조립 AI다. 머리 위치의 고정 RGB 카메라로 배치를 읽고 전문가 시연 96편으로 학습한 행동복제 정책을 실행한다.

**새 배치 50개에서 50회 성공했다.** 양팔이 동시에 60 mm 이상 들어 올리고, 해제·후퇴를 마친 마지막 1초(16.96~17.96초)에 두 부품 모두 수평 오차 1.5 mm 이내, 각도 오차 1° 이내, 삽입 깊이 17.5 mm 이상을 유지해야 한다. 학습과 같은 분포에서 위치만 바꾼 결과다. 첫 영상이 오른쪽으로 1픽셀 밀리면 10회 모두 실패했다. [전체 판정 조건과 실패 분석](REPORT.md)을 함께 확인할 수 있다.

![정상 파지와 한쪽 패드가 모서리에 걸린 실패 비교](results/fit/comparison.png)

## 설치 없이 결과 보기

압축을 모두 푼 뒤 `results/fit/review.html`을 브라우저로 열면 영상 구간과 카메라 조건, 50개 배치별 결과를 선택할 수 있다. 동영상은 같은 폴더에 둔다.

| 자료 | 확인할 내용 |
|---|---|
| [성공·실패 비교 · 29.16초](results/fit/comparison.mp4) | 같은 배치와 가중치에서 입력만 바꾼 실험이다. 6.72초부터 파지를 1/3 속도로 확대한다. 25.16초부터 입력을 정렬하고 처음부터 다시 실행한 결과를 보여준다. |
| [기본 성공 · 17.96초](results/fit/assembly.mp4) | 시드 62000의 접근부터 두 손을 떼고 물러날 때까지 실시간으로 재생한다. |
| [그리퍼 개방 대조 · 11.92초](results/fit/grasp-check.mp4) | 같은 팔 궤적에서 그리퍼를 계속 열어 두면 두 물체 모두 들리지 않는다. |
| [배치별 표](results/fit/report.html) · [CSV](results/fit/trials.csv) · [JSON](results/fit/trials.json) | 기본 정책, 영상 없는 평균 명령, IK 전문가를 같은 50개 배치에서 비교한다. |

## 1. 실행 환경 만들기

아래 명령은 **압축을 푼 폴더의 최상위**에서 차례로 실행한다. 검증 환경은 WSL2의 Ubuntu 26.04, Python 3.11, MuJoCo 4.0.1, EGL이다. CPU로 학습할 수 있다. 기본 평가에 인터넷에서 내려받을 모델, 실물 로봇, 별도 LeRobot 설치는 필요 없다. Python 패키지 설치에는 `uv`를 사용했다.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r scripts/requirements-fit.txt
source .venv/bin/activate
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m assembly.fit_eval --seed 62000
```

마지막 명령은 [제출 가중치](https://huggingface.co/sel0000/Assembly-AI-VLA/blob/26a0291146205290dd53f0f00adb72b4b1bc1537/policy.npz)로 새 장면을 시뮬레이션한다. 예상 결과는 `success=true`, `reason=success`, `max_xy_mm≈0.227`, `hold_samples=26`이다. 새 터미널에서는 활성화와 `export`를 다시 실행한다.

- `uv`가 없다면 Python 3.11의 `python3.11 -m venv .venv`와 `.venv/bin/python -m pip install -r scripts/requirements-fit.txt`로 앞의 두 명령을 대신할 수 있다.
- 화면 없는 Linux에서는 EGL과 OpenGL 드라이버가 필요하다. Mesa 소프트웨어 렌더링을 사용하려면 `export LIBGL_ALWAYS_SOFTWARE=1`을 설정한다. 뷰어가 필요한 경우 디스플레이가 연결된 환경에서 `MUJOCO_GL=glfw python -m assembly.fit_eval --view`를 실행한다. `--wide`는 양팔 전체를 보여준다.
- Windows에서 압축을 풀었다면 WSL 터미널에서 해당 폴더로 이동한다. 예를 들어 `C:\A0912 Assembly`에 풀었다면 `cd "/mnt/c/A0912 Assembly"`로 들어간다.

## 2. 성공과 실패를 같은 배치에서 재현하기

```bash
python -m assembly.fit_eval --seed 62000 --mode bc
python -m assembly.fit_eval --seed 62000 --mode pixel
python -m assembly.fit_eval --seed 62000 --mode pixel --align
```

| 실행 | 예상 판정 | 최대 수평 오차 | 종료 코드 |
|---|---|---:|---:|
| `bc` | 성공 | 0.227 mm | 0 |
| `pixel` | `no_paired_lift` | 267.140 mm | 1 |
| `pixel --align` | `detected_shift_px=[1,0]`, 성공 | 0.227 mm | 0 |

두 번째 명령은 의도한 실패 사례라서 종료 코드 1을 반환한다. 오류 시 중단하는 셸에서는 각 명령을 따로 실행한다. 세 번째 명령은 정렬한 첫 영상으로 **새 시행**을 시작한다. 실행 중 재파지는 수행하지 않는다.

## 3. 포함된 LeRobot 데이터로 다시 학습하기

**빠른 대조**는 시연 96편 전체로 다시 학습하고 62000번에서 6가지 조건을 실행한다. 임시 폴더를 사용한다.

```bash
python -m assembly.fit_reproduce --strict
```

기본 정책·전문가·밝기 80%·정렬 후에는 성공하고, 영상 없는 평균 명령·1픽셀 이동에서는 실패한다. 의도한 실패까지 기준 기록과 일치하면 전체 명령은 0으로 끝난다.

**전체 대조**는 새로 학습한 모델과 실행 기록을 `reproduced/`에 보존한다. 두 번째 실행부터는 새로운 `--output` 폴더를 지정한다. 메모리가 부족하면 `--jobs 2`로 줄인다.

```bash
python -m assembly.fit_reproduce --full --strict --jobs 6 --output reproduced
python -m assembly.fit_eval --checkpoint reproduced/policy.npz --seed 62000
```

| 비교 범위 | 예상값 |
|---|---|
| 새 배치 50개 × 3가지 제어 방식 | `bc` 50/50, `blind` 0/50, `expert` 50/50 |
| 첫 10개 배치 × 3가지 센서 조건 | `dim` 10/10, `pixel` 0/10, `aligned` 10/10 |
| 별도 24개 배치 × 정렬 전후 | `original` 1/24, `registered` 24/24 |

총 228회다. 24개 정렬 비교가 한 쌍씩 실행되므로 진행 표시에는 204개 작업이 나온다. `reproduced/summary.json`에서 `same_verdicts`, `checkpoint_matches`, `exact_match`가 모두 `true`인지 확인한다. [제출본의 재현 결과](results/fit/reproduction.json)와 비교할 수 있다.

`--strict`는 시드별 판정과 측정값, 가중치의 SHA-256을 대조한다. 그래픽 드라이버나 수치 연산 환경에 따라 마지막 자릿수나 첫 영상이 달라질 수 있다. 원인을 구분하려면 새 출력 폴더에서 `--strict`를 빼고 `changed_verdicts`와 `different_measurements`를 확인한다. 판정이 바뀌면 이 경우에도 실패로 끝난다.

## 4. 제출 파일과 물리 기록 검증

아래 명령은 원본 기록을 보존한다. `sha256sum`은 제출 ZIP에 포함된 목록을 이용한다.

```bash
sha256sum -c SHA256SUMS
python -m assembly.fit_audit
python -m assembly.fit_failure --check
python -m assembly.fit_contact_audit --jobs 6 --check
python -m assembly.fit_review --check
python -m pytest -q tests/test_fit*.py tests/test_pack_fit.py
```

- `fit_audit`는 데이터 분할·정책 계수·시행 기록과 대표 배치의 물리 재생을 확인한다. `verified`가 `true`여야 한다.
- `fit_failure --check`는 저장된 실패·카메라 조건과 집계를 확인한다. `python -m assembly.fit_failure --replay --jobs 6`은 두 실험을 다시 시뮬레이션해 비교한다. 이때 10개 배치에 18가지 카메라 위치·자세 변화를 준 시험도 포함된다.
- `fit_contact_audit`는 성공 50회의 물리 구간 449,000개와 그리퍼 개방 대조군을 재실행한다. `fit_review --check`는 브라우저용 결과가 기록과 일치하는지 검사한다.
- 기본 환경에서 별도 LeRobot 작성기가 필요한 테스트는 건너뛴다. 아래 환경을 연결한 뒤 같은 테스트 명령을 실행하면 해당 항목도 검사한다.

## 5. 선택 사항 — 전문가 시연부터 새로 만들기

이미 [학습 데이터 96편](https://huggingface.co/datasets/sel0000/Assembly-AI-VLA)과 [관절·접촉 궤적](https://huggingface.co/datasets/sel0000/Assembly-AI-VLA/tree/13121a27a17f1e1052dec406de98cfe38a117962/traces/expert)이 포함되어 있다. 새로 수집하려면 공식 LeRobot 0.7.1 작성기와 로더를 별도 Python 3.12 환경에 설치한다. 현재 3.11 환경은 활성화한 채 유지한다.

```bash
uv venv --python 3.12 .venv-lerobot
uv pip install --torch-backend cpu --python .venv-lerobot/bin/python -r scripts/requirements-lerobot.txt
export LEROBOT_PYTHON="$PWD/.venv-lerobot/bin/python"
python -m assembly.fit_lerobot verify runs/fit/lerobot
python -m assembly.fit_collect --regenerate sample --episodes 1 --jobs 1
```

검증 결과는 전체 43,104프레임과 공식 로더 표본 288개다. 마지막 명령은 시드 41000의 449개 프레임을 생성한다. `sample/expert/`, `sample/head/`, `sample/lerobot/`을 순서대로 확인할 수 있다. 한 편은 저장 경로 확인용이다.

```bash
python -m assembly.fit_collect --regenerate rebuilt --episodes 96 --jobs 6 --resume
python -m assembly.fit_compare_data rebuilt/lerobot
python -m assembly.fit_reproduce --dataset rebuilt/lerobot --full --strict --jobs 6 --output retrained
```

전체 재수집에서는 43,104장을 다시 렌더링한다. RGB 수집이 중단되면 동일한 첫 명령을 반복한다. 완료된 시연·영상과 확인 기록의 해시가 맞을 때만 재사용한다. 완성된 데이터 폴더나 기존 평가 기록 위에는 다시 쓰지 않는다.

제출 파일은 `sha256sum`으로 검증한다. 다시 수집한 데이터는 [실제 값 비교 코드](assembly/fit_compare_data.py)로 확인한다. `different_file_bytes`에는 저장 시 생성된 식별자나 JSON의 키 순서가 달라진 파일도 나온다. 이 비교는 모든 PNG를 복호화해 RGB·상태·행동·시간, 시연별 출처, 통계값을 검사한다. 하나라도 달라지면 오류로 종료한다. [재수집 검증 결과](results/fit/regeneration.json)

## 6. 구현과 부록

- [물리 장면·IK](assembly/fit_env.py) → [시연·채점](assembly/fit_rollout.py) → [카메라](assembly/fit_camera.py) → [데이터 수집](assembly/fit_collect.py) → [LeRobot](assembly/fit_lerobot.py) → [정책 학습](assembly/fit_policy.py) → [평가](assembly/fit_eval.py) → [재현 검사](assembly/fit_reproduce.py)
- 비교 영상을 다시 만들려면 FFmpeg의 libx264와 한글 글꼴을 준비하고 `python -m assembly.fit_comparison --jobs 6 --output video-rebuilt`를 실행한다. `CUBE_FONTS`로 맑은 고딕 또는 `NotoSansKR-VF.ttf`가 있는 폴더를 지정할 수 있다.
- [이전 실험의 한국어 명령별 집계](ARCHITECTURE.md)는 `python scripts/fit_commands.py`로 확인한다. 이 기록과 과거 위성 조립·온라인 학습 성적은 본시험 집계에서 제외했다.
- `python scripts/pack_fit.py`는 [패키징 코드](scripts/pack_fit.py)로 제출 ZIP을 재구성한다. [Doosan](models/doosan-robot2/LICENSE) · [Robotiq 2F-85](models/mujoco_menagerie/robotiq_2f85/LICENSE) · [공유 모델 자료](models/oresat_1u/source/LICENSE/)의 이용 조건을 함께 제공한다.
