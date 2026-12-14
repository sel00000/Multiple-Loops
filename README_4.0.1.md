# Assembly AI: VLA

[아키텍처와 데이터 파이프라인 PDF](#architecture-and-data-pipeline) · [Model weights](https://huggingface.co/sel0000/Assembly-AI-VLA) · [LeRobot dataset](https://huggingface.co/datasets/sel0000/Assembly-AI-VLA) · [결과 보고서](REPORT.md) · [성공·실패 비교 영상](results/fit/comparison.mp4)

Two Doosan A0912 arms with Robotiq 2F-85 grippers pick up two cubes together and insert them into matching square sockets in MuJoCo. The released **RGB behavior cloning policy** predicts the motion from one head-height camera frame and the initial joint readings. The checkpoint takes no text input.

## Architecture and data pipeline

| 실험 | 아키텍처와 데이터 파이프라인 | 문서 |
|---|---|---|
| **현재 배포본** · 지상 양팔 조립 | 역기구학 시연 96편을 LeRobot 형식으로 저장하고, 행동복제 정책으로 두 팔의 명령을 25 Hz로 생성한다. | [구현과 데이터 흐름](ARCHITECTURE.md) · [시험 보고서 PDF](results/fit/report.pdf) 2쪽에 학습 과정 수록 |
| **이전 연구** · 무중력 위성 조립 | OpenDM이 한국어 지시로 작업을 고르고, PocketDP3와 역기구학이 각각 한 팔을 제어한다. | [한국어 PDF](architecture/diagrams/assembly-design.pdf) · [English PDF](architecture/diagrams/assembly-design-en.pdf) 각 4쪽에 시연 처리 과정 수록 |

Both five-page PDFs cover the earlier zero-gravity study. See pages 2–3 for the model and controller, page 4 for the data pipeline, and page 5 for evaluation. The videos and results below cover the current ground-based experiment.

## 양팔 조립과 한 픽셀의 차이

[![Successful grasp on the left and a missed grasp on the right after a one-pixel shift](results/fit/comparison.png)](results/fit/comparison.mp4)

같은 배치와 가중치에서 카메라 입력만 오른쪽으로 한 픽셀 옮기면 어떻게 될까? 두 팔의 추정 파지 위치가 약 4.6 mm 빗나가 한쪽 손가락이 큐브 모서리에 걸렸다. 10개 배치 모두 두 부품을 동시에 들지 못했다. 입력을 정렬한 뒤 처음부터 다시 실행하면 10회 모두 성공했다.

| 시뮬레이션 시험 | 성공 | 조건 |
|---|---:|---|
| 학습한 행동복제 정책 | **50/50** | 같은 분포에서 새로 뽑은 배치, 최대 수평 오차 0.407 mm |
| 영상 없이 시연 명령을 평균한 정책 | 0/50 | 위와 같은 배치 |
| 정답 좌표를 사용한 IK 전문가 | 50/50 | 위와 같은 배치 |
| 카메라 위치·각도 변화 | 110/180 | 10개 배치 × 18가지 변화, 기본 정책 |
| 카메라 위치·각도 변화와 영상 정렬 | 40/180 | 실행 전 거부 140회 포함 |

파지에 물체 고정 구속을 쓰지 않았다. [접촉 검사](results/fit/contacts.json)에서 운반한 100개 부품 모두 양쪽 패드가 옆면을 잡았다. 부품은 그리퍼를 연 뒤 마지막 약 1.8 mm를 낙하해 안착했다. 실물 로봇 성능과 실행 중 복구는 검증하지 않았다.

- [기본 실행 영상](results/fit/assembly.mp4) · [그리퍼 개방 대조](results/fit/grasp-check.mp4) · [비교 영상](results/fit/comparison.mp4)
- [시행별 CSV](results/fit/trials.csv) · [요약 PDF](results/fit/report.pdf) · [재현 결과](results/fit/reproduction.json)
- 저장소를 복제한 후 `results/fit/review.html`을 브라우저로 열면 영상 구간, 카메라 조건 21개와 50개 배치의 결과를 선택할 수 있다.

## Quick start

Use Python 3.11 and an OpenGL driver. These commands target headless Linux or WSL2 with EGL. For a private checkout, you need access to the GitHub repository and to **both** Hugging Face repositories. The [NumPy policy loader](assembly/fit_policy.py) reads `policy.npz`. LeRobot defines the demonstration format.

```bash
git clone https://github.com/sel00000/Assembly-AI-VLA.git
cd Assembly-AI-VLA
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login  # Only needed when the Hub files require authentication.
python scripts/fetch_artifacts.py
python scripts/fetch_artifacts.py --check
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m assembly.fit_eval --seed 62000
```

The expected result is `success=true` and `max_xy_mm≈0.227`. For the missed grasp, run `python -m assembly.fit_eval --seed 62000 --mode pixel`. It returns exit code 1 with `no_paired_lift`. Add `--align` to test a fresh run with image registration.

## Data and training

GitHub contains the simulator, policy code, reports, evaluation records and videos. [The release manifest](release/artifacts.json) pins both Hugging Face revisions and lists all 157 files, their destinations, sizes and SHA-256 hashes. The downloader restores about 319 MiB, reuses valid local files and verifies each replacement before installation.

| Hugging Face source | Local destination | Purpose |
|---|---|---|
| [Dataset](https://huggingface.co/datasets/sel0000/Assembly-AI-VLA) `data/` and `meta/` | `runs/fit/lerobot/` | 96 training episodes, 43,104 RGB, state and action samples at 25 Hz |
| Dataset `traces/` | `runs/fit/expert/`, `runs/fit/bc/` and `runs/fit/demo_rgb.npz` | Expert and held-out physics traces for auditing |
| [Model](https://huggingface.co/sel0000/Assembly-AI-VLA) `policy.npz` | `results/fit/policy.npz` | NumPy checkpoint for both arms |

Only the LeRobot training split is used for fitting. Keep the evaluation traces out of training. For an offline restore, place the model snapshot in `../HuggingFace/model/` and the dataset snapshot in `../HuggingFace/dataset/`, then run `python scripts/fetch_artifacts.py --from-dir ../HuggingFace`.

```bash
python -m assembly.fit_reproduce --strict
python -m assembly.fit_reproduce --full --strict --jobs 6 --output reproduced
python -m assembly.fit_contact_audit --jobs 6 --check
python -m pytest -q tests
```

The full comparison retrains on 96 episodes and reproduces 228 simulation runs across matched controllers and sensor conditions. Use a fresh output folder for each run. Numerical results can depend on the renderer and numerical libraries. The optional native LeRobot writer tests require the separate Python 3.12 environment in the [Korean guide](SUBMISSION.md).

## 오프라인 제출본 복원

다운로드 후 `python scripts/rebuild_submission.py`를 실행하면 원래 제출본 `submission/A0912-Assembly.zip`을 재구성하고 [기록된 해시](release/verification.json)와 대조한다. [제출용 실행 안내](SUBMISSION.md)는 압축을 푼 폴더의 `README.md`에 해당한다. [SHA256SUMS](release/SHA256SUMS)는 이 ZIP의 내부 목록이다. GitHub 작업 폴더의 데이터는 `python scripts/fetch_artifacts.py --check`로 확인한다.

## Model sources

[Doosan robot](models/doosan-robot2/LICENSE) · [Robotiq 2F-85](models/mujoco_menagerie/robotiq_2f85/LICENSE) · [MuJoCo Menagerie](models/mujoco_menagerie/LICENSE) · [Shared OreSat assets](models/oresat_1u/source/LICENSE/)
