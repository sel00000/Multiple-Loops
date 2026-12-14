<div align="center">

# p1

[한국어](README.md) · [English](README.en.md)

[![Hugging Face Model](docs/badges/model.svg)](https://huggingface.co/sel0000/p1)
[![Hugging Face Dataset](docs/badges/data.svg)](https://huggingface.co/datasets/sel0000/p1)
[![26 tasks](docs/badges/tasks.svg)](docs/tasks/ko.md)
[![Results PDF](docs/badges/report.svg)](results/autonomy/A0912-autonomy.pdf)

<a href="results/autonomy/A0912-autonomous.mp4"><img src="docs/overview.webp" width="100%" alt="p1의 위성 부품 연속 조립과 V자 양팔 동시 삽입"></a>

[39초 시연 영상](results/autonomy/A0912-autonomous.mp4) · [모델 아키텍처](#모델-아키텍처) · [데이터 파이프라인](#데이터-파이프라인) · [PDF](docs/diagrams/p1-ko.pdf) · [전체 과제 갤러리](docs/tasks/ko.md)

</div>

**p1**은 한국어 지시를 받아 두산 A0912와 Robotiq 2F-85로 조립 작업을 수행하는 모델입니다. 고정 테이블에서는 부품을 찾아 위성 본체, 태양광 패널, 커넥터를 순서대로 장착합니다. V자 양팔은 블록 두 개를 동시에 삽입하거나 큐브와 버튼 과제를 수행합니다.

**MuJoCo 4.1.0 시뮬레이션**에서 통합 가중치 한 벌로 실행합니다. 기본 경로에는 Astra, 외부 API, AprilTag, 원격 조작이 필요 없습니다. 이 페이지의 애니메이션은 실제 시뮬레이션을 빠르게 재생한 장면입니다.

## 모델 아키텍처

`p1`은 한국어 지시를 해석하고 **단팔 조립, 양팔 동시 삽입, 큐브·버튼 조작** 중 한 경로를 선택합니다. 점선은 로봇이 동작한 뒤 카메라로 결과를 다시 확인하는 경로입니다.

<p align="center"><a href="docs/diagrams/ko/architecture.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/ko/architecture-mobile.png">
    <img width="100%" src="docs/diagrams/ko/architecture.png" alt="한국어 지시와 고정 가중치로 단팔 조립, 양팔 동시 삽입, 큐브·버튼 제어 중 하나를 선택하는 구조">
  </picture>
</a></p>

**A · 단팔 조립**　상위 정책은 다음 행동을 고르고, 별도의 신경망은 한국어와 RGB-D 관측으로 부품을 고릅니다. 두 정책이 같은 부품을 가리키면 역기구학을 이용해 학습한 경로를 관절 명령으로 바꿉니다. 개수만 지정하면 부품을 놓을 때마다 남은 순서를 다시 계획합니다.

**B · 양팔 동시 삽입**　첫 RGB 영상에서 두 블록과 소켓을 찾습니다. 초기 관절 상태와 검출 위치를 바탕으로 팔마다 449단계의 동작을 한 번에 예측하고, 실행 후 두 블록의 안착을 검사합니다.

**C · 큐브와 버튼**　관측한 장면과 목표를 비교해 이송하거나 누를 순서를 정합니다. 큐브는 그리퍼와의 마찰로 집습니다.

기본 모델은 학습한 정책과 기하 계획을 결합합니다. 대형 VLA 여러 개를 연결하는 방식은 구현하지 않았습니다. OpenDM, PocketDP3, ACT, UMI는 [별도 실험](CAMPAIGN.md)에서 다룹니다.

[벡터 원본](docs/diagrams/ko/architecture.svg) · [세로형](docs/diagrams/ko/architecture-mobile.png) · [실행 코드](scripts/assemble.py) · [제어 경로 상세](docs/diagrams/ko.md#1-모델-아키텍처)

## 데이터 파이프라인

**전문가 시연 144개, 총 47,376프레임**을 LeRobot v3에 기록했습니다. 그림의 점은 각 장면을 촬영한 시점이고, 선은 해당 시연에서 측정한 첫 번째 관절의 각도입니다.

<p align="center"><a href="docs/diagrams/ko/pipeline.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/ko/pipeline-mobile.png">
    <img width="100%" src="docs/diagrams/ko/pipeline.png" alt="단팔과 양팔의 카메라·관절 관측을 정렬하고 검사해 LeRobot v3로 학습한 뒤 센서 보정을 검증하고 독립 평가하는 과정">
  </picture>
</a></p>

단팔은 6가지 작업을 8회씩, 양팔은 동시 삽입을 96회 시연했습니다. 한국어 예문으로 의도와 부품을 구분하는 두 모델을 학습합니다. 비대칭 센서의 파지 오차를 보정한 뒤 별도 검증을 통과한 가중치를 `unified.npz`로 저장합니다.

`task/` 영상 26개는 평가할 목표를 정하는 데 사용했습니다. 학습 시연 144개에는 포함되지 않습니다. [SPHEREx를 참고한 L0–L4 설계](docs/diagrams/ko.md#spherex-설계-참고자료)에서 단계별 산출물과 검증 기준을 확인할 수 있습니다.

[벡터 원본](docs/diagrams/ko/pipeline.svg) · [세로형](docs/diagrams/ko/pipeline-mobile.png) · [관측 기록](docs/diagrams/samples/evidence.json) · [센서 보정](docs/diagrams/ko/adaptation.png) · [학습 재현](#학습-재현)

## p1이 수행한 task 과제

참조 영상 26개에서 색상, 배치와 쌓는 순서를 수동으로 옮겼습니다. 아래는 **p1이 새 배치 `39205`에서 실제 실행한 장면**입니다. 원본 영상은 개별 과제 페이지에서 별도로 확인할 수 있습니다.

| **02** · 4단 탑 | **08** · 외력 후 재배치 | **12** · 12개 웃는 얼굴 |
|:---:|:---:|:---:|
| [![4단 탑](docs/tasks/02/run.webp)](docs/tasks/02/trial.json) | [![외력 후 재배치](docs/tasks/08/run.webp)](docs/tasks/08/trial.json) | [![12개 웃는 얼굴](docs/tasks/12/run.webp)](docs/tasks/12/trial.json) |
| 48.80 s · 완료 | 66.04 s · 완료 | 136.20 s · 완료 |

| **27** · 벽돌 피라미드 3·2·1 | **24** · 16개 전 위치 교환 | **38** · 4×6 퍼즐 · 대각선 |
|:---:|:---:|:---:|
| [![벽돌 피라미드 3·2·1](docs/tasks/27/run.webp)](docs/tasks/27/trial.json) | [![16개 전 위치 교환](docs/tasks/24/run.webp)](docs/tasks/24/trial.json) | [![4×6 퍼즐 · 대각선](docs/tasks/38/run.webp)](docs/tasks/38/trial.json) |
| 149.08 s · 완료 | 204.28 s · 완료 | 19.16 s · 완료 |

**[26개 과제의 시작·동작·종료 장면과 실행 로그](docs/tasks/ko.md)** · 채점 24종은 세 배치에서 72회 모두 완료했고, 그중 51회가 시뮬레이션 시간 120초 이내였습니다. 나머지 21회는 재파지와 이송 등에 시간이 더 필요했습니다.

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

## 성능과 평가 조건

각 실험은 일부 과제가 겹치므로 결과를 합산하지 않습니다.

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
| [task 영상 대응](results/autonomy/friction.json) | 72/72 | 120초 이내 51/72 |
| [A0912 공간 변동](results/autonomy/dex/report.json) | 240/240 | DexBench v1의 m1·m2 공간 조건 변환 |

> **평가 범위**　DexBench의 동결된 배치 조건을 A0912의 사각 핀과 커넥터 삽입에 적용했습니다. 로봇·물체·판정 기준이 달라 공식 DexBench 점수로 사용할 수 없습니다. [변환 명세](Benchmark/autodex/README.md) · [평가 도해](docs/diagrams/ko/evaluation.png)

## 모델 가중치와 데이터셋

GitHub에는 코드와 검증 기록을, Hugging Face에는 학습 가중치와 데이터를 저장합니다. [파일 목록과 SHA-256](release/p1.json)에 두 저장소의 버전을 고정했습니다.

| 다운로드 그룹 | 내용 | 용량 |
|---|---|---:|
| [`runtime`](https://huggingface.co/sel0000/p1/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy) | 기본 추론용 `unified.npz`와 JSON | 0.93 MB |
| [`training`](https://huggingface.co/sel0000/p1/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy) | 보정 전 모델과 양팔 시간 곡선 | 1.11 MB |
| [`legacy`](https://huggingface.co/sel0000/p1/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/table) | PocketDP3, ACT, 의도 분류기 등 | 16.93 MB |
| [`demos`](https://huggingface.co/datasets/sel0000/p1/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/runs) | 두 LeRobot v3 학습 데이터셋 | 614.91 MB |
| [`task`](https://huggingface.co/datasets/sel0000/p1/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task) | 원본 참조 영상 26개 | 105.82 MB |
| [`extra`](https://huggingface.co/datasets/sel0000/p1/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/runs) | 원시 에피소드와 추가 실행 기록 | 271.27 MB |

## 빠른 시작

Linux x86-64 또는 WSL Ubuntu에서 Python 3.11, `uv`, GitHub CLI, EGL과 `libseccomp.so.2`를 준비합니다. 비공개 저장소이므로 두 서비스의 읽기 권한이 필요합니다. 이미 로그인했다면 로그인 단계는 건너뜁니다.

```bash
gh auth login
gh repo clone sel00000/p1
cd p1
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r scripts/requirements-autonomy.txt
uvx --from huggingface_hub==1.33.0 hf auth login
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_p1.py
bash scripts/autonomous_demo.sh --headless
```

기본 다운로드는 `runtime`만 받습니다. 이후 시연은 네트워크 없이 가능합니다. 창을 보려면 WSLg 또는 데스크톱에서 `bash scripts/autonomous_demo.sh view`를 실행합니다.

## 추론과 검증

한국어 명령과 배치 번호를 바꾸어 실행합니다. `--verify`는 저장된 240행을 검사합니다. 같은 조건에서 물리를 다시 실행하려면 `--replay --jobs 4`를 사용합니다.

```bash
bash scripts/offline_autonomy.sh -m scripts.assemble '작업대의 부품 세 개를 모두 조립해 줘' --world examples/autonomy/power.json
bash scripts/offline_autonomy.sh -m scripts.assemble '외력으로 흐트러진 블록을 다시 배치해 줘' --index 39205
bash scripts/offline_autonomy.sh -m Benchmark.autodex --verify
```

전체 복원은 약 1.01GB이며 원본 영상을 저장소 옆의 `../task`에 둡니다. 이름이 같은 파일의 내용이 다르면 중단합니다. 다음 명령은 전체 자료와 기존 실험 기록을 대조합니다.

```bash
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_p1.py all
.venv/bin/python scripts/fetch_p1.py --check all
bash scripts/offline_autonomy.sh -m assembly.autonomy_eval --verify
```

## 학습 재현

전체 복원 후 별도 학습 환경에서 아래 명령을 실행합니다. 학습 결과는 새 경로에 저장합니다.

```bash
uv venv --python 3.11 .venv-train
uv pip install --python .venv-train/bin/python -r scripts/requirements-dm05.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-train/bin/python -m assembly.unified_train --output rerun/base.npz
bash scripts/offline_autonomy.sh -m assembly.adapt --source rerun/base.npz --output rerun/unified.npz --jobs 4
cmp rerun/unified.npz runs/autonomy/unified.npz
```

## 문서와 한계

카메라 보정, 알려진 부품의 색상·형상, 제한된 한국어 문법을 전제로 합니다. 실물 A0912의 성능이나 임의의 새 조립 작업에 대한 일반화는 검증하지 않았습니다. 실제 이전 시 조명, 마찰, 가림, 제어 주기와 카메라 지연을 다시 측정해야 합니다.

- [아키텍처와 데이터 흐름](docs/diagrams/ko.md) · [한국어 PDF](docs/diagrams/p1-ko.pdf) · [English PDF](docs/diagrams/p1-en.pdf)
- [독립 실행, 판정 기준과 실패 분석](AUTONOMY.md) · [실험 계획](architecture/autonomy-spec.md)
- [이전 실험 실행법](README_CAMPAIGN.md) · [PocketDP3, OpenDM, ACT, UMI와 실물 이전](CAMPAIGN.md)

## 출처

로봇과 작업물의 출처 및 이용 조건은 [Doosan](models/doosan-robot2/LICENSE), [Robotiq 2F-85](models/mujoco_menagerie/robotiq_2f85/LICENSE), [OreSat](models/oresat_1u/README.md), [DexBench](Benchmark/DexBench-main/NOTICE)를 참고하세요.

---

**Author: Kyung-Bo Kim**
