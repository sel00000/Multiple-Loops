<div align="center">

<p>
  <picture>
    <source media="(max-width: 640px)" srcset="docs/banners/telepix-ko-mobile.webp">
    <img src="docs/banners/telepix-ko.webp" width="100%" alt="TelePIX Co., Ltd. · Fellowship 과제 (로봇 Physical AI 엔지니어)">
  </picture>
</p>

<p>
  <a href="README.en.md"><img src="docs/badges/english.svg" width="248" alt="English README"></a>
</p>

<h1>Multiple Loops</h1>

<p><strong>한국어로 지시하는 위성 부품 조립</strong></p>
<p>A0912 · 2F-85 · MuJoCo 4.1.0</p>

<p>
  <a href="https://github.com/sel00000">Kyung-Bo Kim</a>
  &middot; TelePIX Fellowship 지원


  
2027 TelePIX Winter Fellowship

Track 2 | Physical AI
Can robots learn to assemble precision components by observing humans at work?
Participants use imitation learning and simulation to develop robotic assembly and inspection techniques and validate them in real-world environments.

TelePIX Co., Ltd.


  
</p>

<p>
  <a href="https://huggingface.co/sel0000/Multiple-Loops"><img src="docs/badges/model.svg" width="130" alt="Hugging Face Model"></a>
  <a href="https://huggingface.co/datasets/sel0000/Multiple-Loops"><img src="docs/badges/data.svg" width="143" alt="Hugging Face Dataset"></a>
  <a href="https://youtu.be/l7eEOlSFSLA"><img src="docs/badges/youtube.svg" width="84" alt="YouTube 시연 영상"></a>
  <a href="Final%20Report.pdf"><img src="docs/badges/final-report.svg" width="123" alt="최종 보고서 PDF"></a>
  <a href="docs/tasks/ko.md"><img src="docs/badges/tasks.svg" width="72" alt="26개 과제"></a>
  <a href="results/autonomy/A0912-autonomy.pdf"><img src="docs/badges/report.svg" width="89" alt="결과 보고서 PDF"></a>
</p>

<p>
  <a href="#demo">시연</a> &middot;
  <a href="#시뮬레이션-환경">환경</a> &middot;
  <a href="#installation"><strong>설치</strong></a> &middot;
  <a href="#data">데이터</a> &middot;
  <a href="#training">학습</a> &middot;
  <a href="#evaluation">평가</a><br>
  <a href="#method">제어 방식</a> &middot;
  <a href="#results">결과</a> &middot;
  <a href="#출처">출처</a>
</p>

</div>

## 소식

- **2026-12-15**　[모델 가중치](https://huggingface.co/sel0000/Multiple-Loops), [LeRobot 시연 144개](https://huggingface.co/datasets/sel0000/Multiple-Loops)를 공개했습니다.

<a id="demo"></a>

## 시연 영상

<p align="center">
  <a href="results/autonomy/A0912-autonomous.mp4"><img src="docs/overview.webp" width="100%" alt="단팔이 위성 부품 세 개를 순서대로 놓고, V자 양팔이 블록 두 개를 동시에 끼우는 MuJoCo 시연"></a>
</p>
<p align="center">
  <a href="results/autonomy/A0912-autonomous.mp4">39초 영상</a> &nbsp;&middot;&nbsp;
  <a href="docs/tasks/ko.md">26개 과제 다시 보기</a> &nbsp;&middot;&nbsp;
  <a href="docs/diagrams/Multiple-Loops-ko.pdf">시스템 도해 PDF</a>
</p>

> **“위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘.”**

첫 장면에서는 두산 A0912 로봇팔이 Robotiq 2F-85 그리퍼로 세 부품을 집어 각각의 고정 장치에 차례로 놓습니다. 다음 장면에서는 V자로 배치한 두 팔이 블록을 하나씩 들어 동시에 소켓에 끼웁니다. 위 미리보기는 시뮬레이션을 빠르게 재생한 장면입니다.

## 왜 Multiple Loops인가요?

“작업대의 부품 세 개를 모두 조립해 줘”처럼 개수만 말하면 로봇이 작업 순서를 정해야 합니다. 부품 하나를 놓고 나면 카메라에 보이는 장면도 달라집니다. **카메라로 언제 다시 확인해야 할까요?** 과제마다 답이 다릅니다.

- **단팔 조립**에서는 부품을 놓을 때마다 안착을 확인하고 남은 순서를 다시 정합니다.
- **큐브 재배치**에서는 이송 후 목표와 현재 장면을 다시 비교합니다. [과제 08](docs/tasks/08/run.webp)에서는 옆으로 밀려난 큐브를 찾아 원래 자리에 돌려놓습니다.
- **양팔 동시 삽입**에서는 첫 RGB 영상과 관절 상태로 팔마다 449개의 명령을 한 번에 예측합니다. 동작 중에는 경로를 갱신하지 않고, 두 블록을 놓은 뒤 결과를 검사합니다.

<p align="center">
  <strong>전문가 시연 144개</strong> &nbsp;&middot;&nbsp;
  <strong>47,376프레임</strong> &nbsp;&middot;&nbsp;
  <strong>기본 다운로드 0.93 MB</strong>
</p>

## 주요 결과와 모델

| 확인할 내용 | MuJoCo 결과 | 관련 자료 |
|---|---|---|
| 한국어 지시를 수행하고 잘못된 지시를 거부하는가? | 조작 **36/36** 완료, 잘못된 지시 **12/12** 거부 | [실행 가중치](https://huggingface.co/sel0000/Multiple-Loops/tree/main/runs/autonomy) · [응답 기록](results/autonomy/independent.json) |
| 센서 손잡이의 위치 차이를 보정하면 어떻게 달라지는가? | 같은 시험 배치에서 **0/10 → 10/10** | [보정 과정](results/autonomy/adapt.json) · [시험 기록](results/autonomy/suite/report.json) |
| 영상에서 옮긴 목표를 세 가지 배치에서 달성하는가? | **72/72** 완료, 그중 **51/72**가 120초 이내 | [과제별 기록](results/autonomy/friction.json) · [채점 범위](#results) |

## 구현과 재현

### 시뮬레이션 환경

아래 PC에서 [단팔·양팔 기본 시연](scripts/autonomous_demo.sh)을 창 없이 실행했습니다. **MuJoCo 물리 계산, 정책 추론, 카메라 렌더링을 모두 CPU에서 처리했습니다.**

| 항목 | 시뮬레이션에 사용한 PC |
|---|---|
| CPU | Intel Core i5-13400 · 10코어 16스레드 |
| 메모리 | PC 32 GB · WSL 2에서 인식한 메모리 약 15.5 GiB |
| GPU | NVIDIA GeForce RTX 4060 · VRAM 8 GB |
| Linux 환경 | WSL 2 · Ubuntu 26.04.1 LTS (x86-64) |
| 실행 환경 | Python 3.11.18 · MuJoCo 4.1.0 · NumPy 2.4.5 |
| [헤드리스 렌더링](scripts/offline_autonomy.sh) | EGL · Mesa 26.0.8 · llvmpipe |

RTX 4060은 [OpenDM DM0.5로 한국어 명령을 추가 검증한 실험](results/autonomy/dm05-triplet.json)에 사용했습니다. 기본 시연에는 GPU가 필요 없습니다.

<a id="빠른-시작"></a>
<a id="installation"></a>

### 설치

**Linux x86-64 또는 WSL Ubuntu**에서 Git, [uv](https://docs.astral.sh/uv/), EGL, `libseccomp.so.2`를 준비하세요. 아래 명령으로 Python 3.11 환경을 만들고 [MuJoCo 4.1.0과 실행 패키지](scripts/requirements-autonomy.txt)를 설치한 뒤 두 시연을 실행합니다. 로그인은 필요 없습니다.

```bash
git clone https://github.com/sel00000/Multiple-Loops.git
cd Multiple-Loops
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r scripts/requirements-autonomy.txt
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_multiple_loops.py
.venv/bin/python scripts/fetch_multiple_loops.py --check
bash scripts/autonomous_demo.sh --headless
```

터미널에 JSON 두 건이 출력됩니다. 각각 `"success": true`이면 설치와 시연이 끝난 것입니다.

| 시연 | `rig` | `steps` | 확인할 동작 |
|---|---|---:|---|
| 단팔 | `A0912_table` | 321 | 위성 본체 → 태양광 패널 → 커넥터 |
| 양팔 | `A0912_V` | 449 | 두 블록을 동시에 삽입한 뒤 그리퍼 열기 |

기본 다운로드는 `unified.npz`와 `unified.json` 두 파일입니다. 설치가 끝나면 오프라인으로 실행할 수 있습니다. 데스크톱이나 WSLg에서 동작을 직접 보려면 `bash scripts/autonomous_demo.sh view`를 실행하세요.

<a id="data"></a>

### 데이터

아래 명령은 모두 `Multiple-Loops/`에서 실행합니다. [다운로드 스크립트](scripts/fetch_multiple_loops.py)는 필요한 파일만 받고 [버전과 SHA-256](release/multiple-loops.json)을 대조합니다. 같은 경로에 내용이 다른 파일이 있으면 덮어쓰기 전에 중단합니다.

```text
Multiple-Loops/
├── runs/autonomy/         unified.npz, unified.json, base.npz, base.json
├── runs/table/lerobot/    단팔 시연 48개
├── runs/fit/lerobot/      양팔 시연 96개
└── results/earth_dual/    dual.npz
VLA/                       PocketDP3, OpenDM
```

| 목적 | `fetch_multiple_loops.py` 인수 | 필요한 자료 |
|---|---|---|
| [기본 시연](#installation) | 생략 | 실행 가중치와 메타데이터 |
| [학습 재현](#training) | `training demos` | 보정 전 모델, 동작 시간 곡선, LeRobot 시연 |
| [저장된 평가 검증](#evaluation) | `training` | 보정 전 모델 |
| [전체 복원](#checkpoints) | `all` | 공개 파일 373개와 이전 실험 소스 85개 |

<a id="smoke-tests"></a>

### 실행 확인

첫 번째 명령은 로봇이 작업대의 세 부품을 보고 조립 순서를 정하게 합니다. 두 번째 명령은 옆으로 밀려난 큐브를 찾아 다시 배치하게 합니다.

```bash
bash scripts/offline_autonomy.sh -m scripts.assemble \
  '작업대의 부품 세 개를 모두 조립해 줘' --world examples/autonomy/power.json
bash scripts/offline_autonomy.sh -m scripts.assemble \
  '외력으로 흐트러진 블록을 다시 배치해 줘' --index 39205
```

`--world`는 작업대의 부품 목록을, `--index`는 배치를 지정합니다. 첫 명령의 `plan`은 `satellite_join → panel_mount → part_fit`, 두 번째는 `case:08`입니다. 끝에 `--out trial.json`을 붙이면 관측과 행동을 새 파일에 저장합니다. [지원하는 지시문](Benchmark/challenge.json)에서 다른 예시를 볼 수 있습니다.

<a id="training"></a>

### 학습 재현

#### 1. 시연 데이터로 기본 모델 학습

단팔 시연 48개와 양팔 시연 96개를 받습니다. 학습 패키지는 별도 환경에 설치합니다. `rerun/` 아래의 출력 파일은 새 이름이어야 합니다.

```bash
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_multiple_loops.py training demos
.venv/bin/python scripts/fetch_multiple_loops.py --check training demos
uv venv --python 3.11 .venv-train
uv pip install --python .venv-train/bin/python -r scripts/requirements-dm05.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-train/bin/python -m assembly.unified_train --output rerun/base.npz
```

#### 2. 비대칭 센서의 파지 위치 보정

센서 몸체와 손잡이의 중심 차이를 관측해 여섯 가지 보정 계수를 비교합니다. 훈련용 배치 네 곳에서 모두 성공한 계수를 다른 네 곳에서 검증한 뒤 가중치를 저장합니다.

```bash
bash scripts/offline_autonomy.sh -m assembly.adapt \
  --source rerun/base.npz --output rerun/unified.npz --jobs 4
cmp rerun/unified.npz runs/autonomy/unified.npz
```

`cmp`가 출력 없이 종료 코드 0을 반환하면 다시 만든 가중치가 배포본과 바이트 단위로 일치합니다. [학습 코드](assembly/unified_train.py) · [보정 코드](assembly/adapt.py) · [보정 결과](docs/diagrams/ko/adaptation.png)

<a id="evaluation"></a>

### 평가

| 확인할 항목 | 명령 | 추가 다운로드 |
|---|---|---|
| A0912 공간 변동 시험 240건의 기록과 점수 | `Benchmark.autodex --verify` | 없음 |
| 같은 조건에서 물리 시뮬레이션 240회 재실행 | `Benchmark.autodex --replay --jobs 4` | 없음 |
| 기본 시험 기록과 과제 정의 | `assembly.autonomy_eval --verify` | `training` |

```bash
# 저장된 공간 변동 시험 검증
bash scripts/offline_autonomy.sh -m Benchmark.autodex --verify

# 선택 사항 · 물리 시뮬레이션 240회 재실행
bash scripts/offline_autonomy.sh -m Benchmark.autodex --replay --jobs 4

# 기본 시험 기록 검증
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_multiple_loops.py training
bash scripts/offline_autonomy.sh -m assembly.autonomy_eval --verify
```

`--verify`는 저장된 기록을 다시 검사합니다. 시뮬레이션까지 다시 실행하는 `--replay`에서는 부동소수점 연산 환경의 차이가 결과에 나타날 수 있습니다. [시험별 판정 기준](AUTONOMY.md) · [A0912 변환 명세](Benchmark/autodex/README.md)

<a id="checkpoints"></a>

### 모델 가중치와 데이터셋

모든 명령은 `runtime`을 기본으로 포함합니다. 아래 용량은 각 그룹에 속한 파일만 합한 값입니다.

| 다운로드 그룹 | 내용 | 용량 |
|---|---|---:|
| [`runtime`](https://huggingface.co/sel0000/Multiple-Loops/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy) | 기본 추론용 `unified.npz`와 JSON | 0.93 MB |
| [`training`](https://huggingface.co/sel0000/Multiple-Loops/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy) | 보정 전 모델과 양팔 시간 곡선 | 1.11 MB |
| [`legacy`](https://huggingface.co/sel0000/Multiple-Loops/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/table) | PocketDP3, ACT, 의도 분류기 등 | 16.93 MB |
| [`demos`](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/0afc347511342cd0e7f1ae2fe0897c63c7c2106e/runs) | 두 LeRobot v3 학습 데이터셋 | 614.91 MB |
| [`extra`](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/0afc347511342cd0e7f1ae2fe0897c63c7c2106e/runs) | 원시 에피소드와 추가 실행 기록 | 271.27 MB |

전체 복원은 Hugging Face에서 약 905 MB를 받고 GitHub에서 [고정 버전의 PocketDP3와 OpenDM 소스](release/vla.json)도 가져옵니다. 두 번째 명령은 네트워크 없이 로컬 파일을 검사합니다.

```bash
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_multiple_loops.py all
.venv/bin/python scripts/fetch_multiple_loops.py --check all
```

<details>
<summary>이전 AprilTag 시연과 선택 사항인 OpenDM 검사</summary>

전체 복원과 학습 환경 설치를 마쳤다면 다음 명령으로 이전 단팔·양팔 시연을 실행할 수 있습니다.

```bash
ASSEMBLY_PYTHON="$PWD/.venv-train/bin/python" bash scripts/demo.sh both --headless
```

이 두 시연은 AprilTag를 사용합니다. [OpenDM 한국어 지시 검사](README_CAMPAIGN.md)에는 BF16을 지원하는 CUDA GPU와 [Dexmal DM0.5 가중치](https://huggingface.co/Dexmal/DM05/tree/5cd18734814abb075a9ccfd9ad6d16777b5cf10e) 약 11 GB가 추가로 필요합니다. `.venv-train/bin/python -m assembly.dm05`로 따로 받습니다.

</details>

<a id="method"></a>

## 제어 방식

### 모델 아키텍처

[실행기](scripts/assemble.py)는 한국어 지시를 해석해 세 경로 중 하나를 선택합니다. 그림의 점선은 동작 후 카메라로 결과를 다시 확인하는 경로입니다.

<p align="center"><a href="docs/diagrams/ko/architecture.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/ko/architecture-mobile.png">
    <img width="100%" src="docs/diagrams/ko/architecture.png" alt="한국어 지시와 고정 가중치로 단팔 조립, 양팔 동시 삽입, 큐브·버튼 제어 중 하나를 선택하는 구조">
  </picture>
</a></p>

| 경로 | 관측과 판단 | 동작 |
|---|---|---|
| A · 단팔 조립 | 상위 정책이 고른 부품과 별도 신경망이 한국어·RGB-D 관측으로 찾은 부품이 일치해야 합니다. | 학습한 경로를 역기구학으로 관절 명령으로 바꾸고 놓은 부품의 안착을 확인합니다. |
| B · 양팔 동시 삽입 | 첫 RGB 영상에서 각 팔이 다룰 블록과 소켓을 찾습니다. | 시작 관절 상태를 포함해 두 팔의 궤적을 예측하고 25 Hz로 실행합니다. |
| C · 큐브와 버튼 | 현재 장면과 목표를 대조해 옮길 큐브나 누를 버튼을 고릅니다. | 두 그리퍼 패드의 마찰로 큐브를 집고 이송 뒤 지지 관계와 장애물을 다시 확인합니다. |

기본 시연에는 외부 API, 원격 조작, AprilTag가 필요 없습니다. [OpenDM, PocketDP3, ACT, UMI 실험](CAMPAIGN.md)은 별도로 실행합니다.

[벡터 원본](docs/diagrams/ko/architecture.svg) · [세로형](docs/diagrams/ko/architecture-mobile.png) · [제어 경로 상세](docs/diagrams/ko.md#1-모델-아키텍처)

#### 피드백 루프 설계

이 설계 구상에서는 **조립에 실패하면 작업 순서를 다시 짜고, 성공하면 그 절차를 다음 계획에 재사용합니다.** 사람이 UMI로 동작을 바로잡으면 Live Imitation으로 행동 정책을 갱신합니다. 그림의 VLA 1–4는 시각·언어·행동(VLA) 시스템의 네 가지 역할을 나타냅니다.

<p align="center"><a href="docs/diagrams/ko/feedback-loops.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/ko/feedback-loops-mobile.png">
    <img width="100%" src="docs/diagrams/ko/feedback-loops.png" alt="설계 구상에서 시각 검사 실패와 성공 경험은 VLA 2의 작업 계획에 반영되고, UMI 교정은 Live Imitation을 거쳐 PocketDP3로 전달됩니다.">
  </picture>
</a></p>

[벡터 원본](docs/diagrams/ko/feedback-loops.svg) · [기본 시연의 재계획](scripts/goal_assembly.py) · [검증 기록으로 기술 선택](assembly/experience.py)

#### 단팔 실험의 제어와 학습

이전 단팔 실험의 `guided` 모드는 **작업별 PocketDP3와 소형 궤적 모델이 예측한 위치를 비교**했습니다. 두 예측의 차이가 60 mm를 넘으면 팔을 멈췄습니다. 목표 높이가 310 mm보다 낮고 차이가 25 mm 미만일 때는 소형 모델로 위치를 보정했습니다. 그리퍼 개폐는 PocketDP3가 담당했습니다.

<p align="center"><a href="docs/diagrams/ko/single-arm-experiments.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/ko/single-arm-experiments-mobile.png">
    <img width="100%" src="docs/diagrams/ko/single-arm-experiments.png" alt="승인한 명령은 RGB-D 위치 추정과 두 모델의 궤적 비교를 거쳐 MuJoCo에서 실행합니다. 명령을 보류하면 사람이 UMI로 조작할 수 있습니다.">
  </picture>
</a></p>

`operate` 모드에서 OpenDM DM0.5가 명령을 보류하면 사람이 UMI로 조작할 수 있습니다. ACT는 성공한 수동 시연을 학습합니다. 별도의 `live` 모드에서 Live Imitation은 성공한 시연 중 조작자가 개입한 구간만 학습합니다.

[벡터 원본](docs/diagrams/ko/single-arm-experiments.svg) · [위치 보정 코드](assembly/grounded.py) · [UMI 개입과 학습](README_CAMPAIGN.md#사람의-개입과-act)

### 데이터 파이프라인

두 로봇 구성의 제어 주기가 달라 시연을 두 개의 LeRobot v3 데이터셋으로 저장했습니다. 아래 곡선은 첫 번째 관절의 각도이며, 점은 위쪽 영상의 촬영 시점입니다.

<p align="center"><a href="docs/diagrams/ko/pipeline.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/ko/pipeline-mobile.png">
    <img width="100%" src="docs/diagrams/ko/pipeline.png" alt="단팔과 양팔의 카메라·관절 관측을 정렬하고 검사해 LeRobot v3로 학습한 뒤 센서 보정을 검증하고 독립 평가하는 과정">
  </picture>
</a></p>

| 구성 | 전문가 시연 | 제어 주기 | 프레임 |
|---|---:|---:|---:|
| [단팔](results/campaign/lerobot.json) | 6가지 작업 × 8회 | 10 Hz | 4,272 |
| [V자 양팔](results/campaign/lerobot_pair.json) | 동시 삽입 96회 | 25 Hz | 43,104 |

한국어 예문으로 의도와 부품을 분류하는 두 모델을 학습합니다. 원본 영상 26개에서는 색상과 목표 배치, 쌓는 순서를 수동으로 옮겨 [평가 과제](assembly/transfer_cases.py)를 정의했습니다. 이 영상은 동작 학습에 사용한 144개 시연에서 제외했습니다.

[벡터 원본](docs/diagrams/ko/pipeline.svg) · [세로형](docs/diagrams/ko/pipeline-mobile.png) · [관측 기록](docs/diagrams/samples/evidence.json) · [L0–L4 처리 단계](docs/diagrams/ko.md#spherex-설계-참고자료)

<a id="results"></a>

## 결과

### 성능과 평가 조건

모든 수치는 **MuJoCo 시뮬레이션**에서 측정했습니다. 일부 시험에 같은 과제가 포함되어 있어 성공 횟수는 시험별로 구분했습니다.

| 시험 | 결과 | 평가 조건 |
|---|---:|---|
| [독립 실행](results/autonomy/independent.json) | 36/36 | 한국어 조작 지시 완료. 탐색 2건 별도 |
| [잘못된 지시](results/autonomy/independent.json) | 12/12 | 동작 전 거부 |
| [단팔](results/autonomy/suite/report.json) | 70/70 | 7종 × 10배치 |
| [연속 조립](results/autonomy/suite/report.json) | 20/20 | 4가지 순서 × 5배치 |
| [V자 양팔](results/autonomy/suite/report.json) | 10/10 | 두 블록 동시 삽입 |
| [세 부품 자동 계획](results/autonomy/novel/report.json) | 35/35 | 7종에서 세 부품을 고르는 모든 조합 |
| [외부 목표](results/autonomy/novel/unassisted.json) | 3/3 | 새 RGB-D 목표를 별도로 채점 |
| [센서 보정 전후](results/autonomy/suite/report.json) | 0/10 → 10/10 | 동일한 보류 배치에서 비교 |
| [영상 기반 과제](results/autonomy/friction.json) | 72/72 | 120초 이내 51/72 |
| [A0912 공간 변동](results/autonomy/dex/report.json) | 240/240 | DexBench v1의 m1·m2 공간 조건 변환 |

> **평가 범위**　DexBench v1의 m1·m2 공간 조건을 A0912의 사각 핀과 커넥터 삽입에 적용했습니다. 로봇과 물체, 성공 조건이 달라 공식 DexBench 점수로 사용할 수 없습니다. [변환 명세](Benchmark/autodex/README.md) · [평가 도해](docs/diagrams/ko/evaluation.png)

### 영상에서 옮긴 과제 26개

채점 대상 24가지를 세 배치에서 실행해 **72회 모두 완료**했습니다. 이 중 51회는 시뮬레이션 시간 120초 안에 끝났고, 나머지 21회는 재파지와 이송 등에 시간이 더 걸렸습니다. 아래는 배치 `39205`에서 실행한 장면입니다. 각 이미지를 누르면 해당 실행 기록이 열립니다.

| **02** · 4단 탑 | **08** · 외력 후 재배치 | **12** · 12개 웃는 얼굴 |
|:---:|:---:|:---:|
| [![4단 탑](docs/tasks/02/run.webp)](docs/tasks/02/trial.json) | [![외력 후 재배치](docs/tasks/08/run.webp)](docs/tasks/08/trial.json) | [![12개 웃는 얼굴](docs/tasks/12/run.webp)](docs/tasks/12/trial.json) |
| 48.80 s · 완료 | 66.04 s · 완료 | 136.20 s · 완료 |

| **27** · 벽돌 피라미드 3·2·1 | **24** · 16개 전 위치 교환 | **38** · 4×6 퍼즐 · 대각선 |
|:---:|:---:|:---:|
| [![벽돌 피라미드 3·2·1](docs/tasks/27/run.webp)](docs/tasks/27/trial.json) | [![16개 전 위치 교환](docs/tasks/24/run.webp)](docs/tasks/24/trial.json) | [![4×6 퍼즐 · 대각선](docs/tasks/38/run.webp)](docs/tasks/38/trial.json) |
| 149.08 s · 완료 | 204.28 s · 완료 | 19.16 s · 완료 |

[과제별 시작·실행·종료 장면](docs/tasks/ko.md) · [전체 로그](results/autonomy/friction.json)

<details><summary>과제 26개 전체 결과 펼치기</summary>

| 번호 | 과제와 실행 장면 | 완료 | 120초 이내 | 배치 39205 |
|---|---|---:|---:|---:|
| 01 | [4개 교차 재배치](docs/tasks/01/run.webp) | 3/3 | 3/3 | [51.68 s](docs/tasks/01/trial.json) |
| 02 | [4단 탑](docs/tasks/02/run.webp) | 3/3 | 3/3 | [48.80 s](docs/tasks/02/trial.json) |
| 03 | [밀집된 2단 더미 분리](docs/tasks/03/run.webp) | 3/3 | 0/3 | [155.36 s](docs/tasks/03/trial.json) |
| 04 | [2단 탑 네 쌍](docs/tasks/04/run.webp) | 3/3 | 3/3 | [108.84 s](docs/tasks/04/trial.json) |
| 06 | [4×6 퍼즐 · 24회](docs/tasks/06/run.webp) | 3/3 | 3/3 | [15.20 s](docs/tasks/06/trial.json) |
| 07 | [10개 열 재배치](docs/tasks/07/run.webp) | 3/3 | 3/3 | [72.36 s](docs/tasks/07/trial.json) |
| 08 | [외력 후 재배치](docs/tasks/08/run.webp) | 3/3 | 3/3 | [66.04 s](docs/tasks/08/trial.json) |
| 12 | [12개 웃는 얼굴](docs/tasks/12/run.webp) | 3/3 | 0/3 | [136.20 s](docs/tasks/12/trial.json) |
| 14 | [12개 격자 재배치](docs/tasks/14/run.webp) | 3/3 | 3/3 | [71.12 s](docs/tasks/14/trial.json) |
| 15 | [16개 격자 재배치](docs/tasks/15/run.webp) | 3/3 | 3/3 | [74.28 s](docs/tasks/15/trial.json) |
| 16 | [3단 쌍둥이 탑](docs/tasks/16/run.webp) | 3/3 | 0/3 | [120.80 s](docs/tasks/16/trial.json) |
| 17 | [3·2·2·1 계단](docs/tasks/17/run.webp) | 3/3 | 0/3 | [129.12 s](docs/tasks/17/trial.json) |
| 18 | [8개 · 3열 패턴](docs/tasks/18/run.webp) | 3/3 | 3/3 | [89.12 s](docs/tasks/18/trial.json) |
| 19 | [8개 · 엇갈림](docs/tasks/19/run.webp) | 3/3 | 3/3 | [88.52 s](docs/tasks/19/trial.json) |
| 20 | [16개 무작위 배치](docs/tasks/20/run.webp) | 3/3 | 0/3 | [205.08 s](docs/tasks/20/trial.json) |
| 24 | [16개 전 위치 교환](docs/tasks/24/run.webp) | 3/3 | 0/3 | [204.28 s](docs/tasks/24/trial.json) |
| 27 | [벽돌 피라미드 3·2·1](docs/tasks/27/run.webp) | 3/3 | 0/3 | [149.08 s](docs/tasks/27/trial.json) |
| 32 | [4개 · 좌우 간격](docs/tasks/32/run.webp) | 3/3 | 3/3 | [24.72 s](docs/tasks/32/trial.json) |
| 33 | [4개 · 안쪽으로](docs/tasks/33/run.webp) | 3/3 | 3/3 | [38.04 s](docs/tasks/33/trial.json) |
| 34 | [4개 · 쌓인 큐브 분리](docs/tasks/34/run.webp) | 3/3 | 3/3 | [47.52 s](docs/tasks/34/trial.json) |
| 35 | [8개 · 빈칸 패턴](docs/tasks/35/run.webp) | 3/3 | 3/3 | [53.16 s](docs/tasks/35/trial.json) |
| 36 | [4×6 퍼즐 · 혼합색](docs/tasks/36/run.webp) | 3/3 | 3/3 | [15.40 s](docs/tasks/36/trial.json) |
| 37 | [4×6 퍼즐 · 전체 반전](docs/tasks/37/run.webp) | 3/3 | 3/3 | [18.04 s](docs/tasks/37/trial.json) |
| 38 | [4×6 퍼즐 · 대각선](docs/tasks/38/run.webp) | 3/3 | 3/3 | [19.16 s](docs/tasks/38/trial.json) |
| 41 | [자유 누르기](docs/tasks/41/run.webp) | 미채점 | — | [31.00 s](docs/tasks/41/trial.json) |
| W0 | [경로 후보 비교](docs/tasks/W0/run.webp) | 미채점 | — | [111.36 s](docs/tasks/W0/trial.json) |

배치 `0`은 기준, `8167`은 개발에 사용한 배치, `39205`는 추가 배치입니다. 41과 W0은 성공 조건이 없는 탐색 과제입니다. 원본의 위치와 카메라 궤적은 달라질 수 있습니다.

</details>

## 한계와 추가 문서

카메라 보정값과 부품의 색상·형상을 알고 있으며, 지원하는 한국어 문법 안에서 지시한다고 가정합니다. 단팔은 부품별로 분리된 고정 장치를 사용합니다. 실제 위성의 체결과 전기 접촉, 실물 A0912의 성능, 미등록 부품에 대한 일반화는 검증하지 않았습니다.

- [시스템 도해](docs/diagrams/ko.md) · [한국어 PDF](docs/diagrams/Multiple-Loops-ko.pdf) · [English PDF](docs/diagrams/Multiple-Loops-en.pdf)
- [독립 실행과 실패 분석](AUTONOMY.md) · [실험 설계](architecture/autonomy-spec.md)
- [이전 실험 실행법](README_CAMPAIGN.md) · [실물 이전 검토](CAMPAIGN.md)

## 출처

Multiple Loops는 [Assembly-AI-VLA](https://github.com/sel00000/Assembly-AI-VLA)의 [양팔 조립 실험](README_4.0.1.md)을 바탕으로 개발했습니다. 이 프로젝트에서 [한국어 작업 계획](assembly/mission.py), [통합 정책 학습](assembly/unified_train.py), [센서 오차 보정](assembly/adapt.py), [시뮬레이션 검증](assembly/autonomy_eval.py)을 구현했습니다.

### 시뮬레이션과 데이터

| 원본 | 프로젝트에서 활용한 부분 |
|---|---|
| [Google DeepMind · MuJoCo](https://github.com/google-deepmind/mujoco) | [물리 시뮬레이션과 카메라 렌더링](assembly/workcell.py) |
| [Doosan Robotics · A0912](https://github.com/DoosanRobotics/doosan-robot2/tree/8a17c43590f30ed21b229fa9beb0047e66def641/dsr_description2) · [라이선스](models/doosan-robot2/LICENSE) | 제조사의 URDF와 STL을 사용해 [로봇팔과 그리퍼를 결합](assembly/robot_model.py)했습니다. |
| [MuJoCo Menagerie · Robotiq 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/robotiq_2f85) · [라이선스](models/mujoco_menagerie/robotiq_2f85/LICENSE) | 그리퍼 형상, 관절, 개폐 구동부를 [조립 모델](models/a0912_2f85_from_urdf.xml)에 반영했습니다. |
| Portland State Aerospace Society · [OreSat 구조체](https://github.com/oresat/oresat-structure/tree/4c02299f908e8b60afd23ca562b4ec418d51ce56) · [태양전지판](https://github.com/oresat/oresat-solar-hardware/tree/2be97dc431706d57386c4c4c96ae98f98445a45f/solar-module-1u-gaas) | 1U 위성과 패널의 외형을 변환했습니다. [원본 설계, 물리 속성 가정과 이용 조건](models/oresat_1u/README.md) |
| [Hugging Face · LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) | MuJoCo에서 생성한 전문가 시연을 [단팔 48개](assembly/lerobot_data.py)와 [양팔 96개](assembly/fit_lerobot.py)로 나누어 저장하고 다시 읽어 검증했습니다. |
| 프로젝트 제공 영상 26개 | 영상에서 색상과 목표 배치를 읽어 [평가 과제](assembly/transfer_cases.py)로 옮겼습니다. 동작 학습에서는 제외했습니다. |
| [RLWRLD · DexBench](https://github.com/RLWRLD/DexBench/tree/dd7630f87bf8ab34a16ee1ab12bf738836060ff8) · [고지](Benchmark/DexBench-main/NOTICE) · [라이선스](Benchmark/DexBench-main/source/dexbench_arena/LICENSE) | v1 채점 코드와 m1·m2 공간 조건을 사용했습니다. [A0912용 변환과 원본 해시](Benchmark/autodex/README.md)를 확인할 수 있습니다. 240회 결과는 로컬 평가입니다. |

### 학습 방법과 별도 실험

| 논문 또는 구현 | 적용 범위 |
|---|---|
| [Experience-time Scaling and the Dawn of Post-weight Robotics](https://experience-time-scaling.github.io/) | [검증 배치에서 세 후보를 비교](assembly/experience.py)하고 처음 실패한 단계와 전체 성공 여부를 기록해 기술을 재사용했습니다. [작업별 연습 기록](results/campaign/records) |
| Muppidi 외 · [Live Imitation](https://arxiv.org/abs/2612.16126v1) · [원본 코드](https://github.com/Aneeshers/live-imitation) | [개입 구간 학습](assembly/live_model.py)과 [실행 중 가중치 갱신](assembly/live_learning.py)을 적용했습니다. [사각 핀 시험](results/campaign/live-test.json)은 스크립트가 개입했습니다. |
| Ze 외 · [DP3](https://arxiv.org/abs/2403.03954v7) · Zhang 외 · [PocketDP3](https://arxiv.org/abs/2601.22018) · [원본 코드](https://github.com/jhz1192/PocketDP3/tree/5e20a58f102848daf6014e64df6517787b464ee2) | 3차원 점군 기반 정책을 참고해 이전 단팔 실험에서 [PocketDP3를 학습](assembly/learning.py)했습니다. |
| Dexmal · [OpenDM](https://github.com/dexmal/opendm/tree/03f799120d425ead51d9482bb1da950b6dabade9) · [DM0.5 가중치](https://huggingface.co/Dexmal/DM05/tree/5cd18734814abb075a9ccfd9ad6d16777b5cf10e) | 고정한 모델의 영상·언어 특징으로 [의도 분류기](assembly/dm05_intent.py)를 학습했습니다. `--dm05`를 지정하면 [6개 작업의 지시를 추가 검사](assembly/mission_dm.py)합니다. |
| Zhao 외 · [ACT](https://arxiv.org/abs/2304.13705) · Chi 외 · [UMI](https://arxiv.org/abs/2402.10329) | [소형 ACT 방식의 행동 묶음 예측](assembly/learning.py)과 [시뮬레이터용 자세·그립 입력](assembly/remote.py)을 구현했습니다. 실물 UMI는 장치별 드라이버가 필요합니다. |
| [AprilRobotics · AprilTag](https://github.com/AprilRobotics/apriltag#pose-estimation) · [OpenCV](https://github.com/opencv/opencv) | [이전 거리 추정 실험](assembly/apriltag.py)에서 36h11 태그와 깊이 영상을 결합했습니다. 기본 시연은 태그 없이 실행합니다. |

### 데이터 처리와 그림 설계

- **SPHEREx**　[Crill 외, Sky Simulator 그림 1](https://arxiv.org/abs/2505.24856v1)의 입출력 구분, [Bock 외, Satellite Mission 그림 14](https://arxiv.org/abs/2511.02985v2)의 단계별 산출물, [Akeson 외, Processing Pipeline 그림 1](https://arxiv.org/abs/2511.15823v2)의 병렬 보정 경로를 참고했습니다. [L0–L4의 로봇 데이터와 검사 기준](docs/diagrams/ko.md#spherex-설계-참고자료)은 이 프로젝트에서 정의했습니다.

## Author

**[Kyung-Bo Kim](https://github.com/sel00000)**
