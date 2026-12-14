# p1 · 시스템 도해

[English](en.md) · [발표용 PDF](p1-ko.pdf) · [처음으로](../../README.md)

## 1. 모델 아키텍처

p1은 한국어 지시를 세 제어 경로로 나눕니다. 단팔 조립과 큐브 조작은 결과를 다시 관측하고, 양팔 동시 삽입은 첫 관측으로 동작을 결정합니다.

<a href="ko/architecture.png"><picture><source media="(max-width: 740px)" srcset="ko/architecture-mobile.png"><img width="100%" src="ko/architecture.png" alt="모델 아키텍처"></picture></a>

상위 정책은 연속된 1~4개 문자를 특징으로 사용해 의도를 추정합니다. 단팔의 부품 분류기는 은닉 유닛 64개로 7종을 구분하고 깊이 관측과 대조합니다. 두 정책의 선택이 다르면 동작을 보류합니다. 부품 수만 지정한 경우 [목표 계획기](../../scripts/goal_assembly.py)가 매번 남은 순서를 다시 정합니다.

[SVG](ko/architecture.svg) · [`scripts/assemble.py`](../../scripts/assemble.py) · [`assembly/autonomous.py`](../../assembly/autonomous.py) · [`assembly/unified_model.py`](../../assembly/unified_model.py) · [`scripts/friction.py`](../../scripts/friction.py)

<details><summary>수정 가능한 Mermaid 흐름도</summary>

```mermaid
flowchart TD
    accTitle: 모델 아키텍처
    accDescr: p1은 한국어 지시를 세 제어 경로로 나눕니다. 단팔 조립과 큐브 조작은 결과를 다시 관측하고, 양팔 동시 삽입은 첫 관측으로 동작을 결정합니다.
    command["한국어 지시"] --> dispatch["scripts.assemble"]
    weights["unified.npz + JSON"] --> dispatch
    dispatch --> table["단팔 · RGB-D · 두 정책 일치"]
    dispatch --> pair["양팔 · 첫 RGB와 관절 상태"]
    dispatch --> cases["블록과 버튼 · 목표와 현재 장면"]
    table --> ik["역기구학 · 10 Hz · 재관측"]
    pair --> bc["행동복제 · 25 Hz · 개루프"]
    cases --> plan["마찰 파지 또는 누르기"]
    ik --> score["물리 결과 판정"]
    bc --> score
    plan --> score
    ik -.-> table
    plan -.-> cases
```

</details>

## 2. 데이터 파이프라인

단팔과 양팔의 시연을 서로 다른 주기로 기록해 각각 학습합니다. 센서 보정을 검증하고 가중치를 고정한 뒤 정해진 배치에서 평가합니다.

<a href="ko/pipeline.png"><picture><source media="(max-width: 740px)" srcset="ko/pipeline-mobile.png"><img width="100%" src="ko/pipeline.png" alt="데이터 파이프라인"></picture></a>

맨 위의 영상은 단팔 패널 장착 시연 24번과 양팔 동시 삽입 시연 0번의 RGB 관측입니다. 점은 왼쪽부터 각 영상에 해당하는 시점입니다. J1은 첫 번째 관절의 실제 각도이며, 양팔은 1번 팔을 표시했습니다. 두 그래프의 축 범위가 다릅니다.

[SVG](ko/pipeline.svg) · [`assembly/unified_train.py`](../../assembly/unified_train.py) · [`runs/autonomy/unified.json`](https://huggingface.co/sel0000/p1/blob/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy/unified.json) · [`results/campaign/lerobot.json`](../../results/campaign/lerobot.json) · [`results/campaign/lerobot_pair.json`](../../results/campaign/lerobot_pair.json)

<details><summary>수정 가능한 Mermaid 흐름도</summary>

```mermaid
flowchart TD
    accTitle: 데이터 파이프라인
    accDescr: 단팔과 양팔의 시연을 서로 다른 주기로 기록해 각각 학습합니다. 센서 보정을 검증하고 가중치를 고정한 뒤 정해진 배치에서 평가합니다.
    single["L0 · 단팔 시연 48개"] --> t1["L1 · 10 Hz"]
    dual["L0 · 양팔 시연 96개"] --> p1["L1 · 25 Hz"]
    t1 --> t2["L2 · 깊이와 관절 한계"]
    p1 --> p2["L2 · 시드와 첫 영상 중복 검사"]
    t2 --> table["L3 · LeRobot v3 · 4,272 × 7D"]
    p2 --> pair["L3 · LeRobot v3 · 43,104 × 14D"]
    table --> basis["공통 궤적 기저"]
    pair --> poly["팔별 다항 회귀"]
    basis --> base["base.npz"]
    poly --> base
    language["한국어 학습 예문과 동작 시간 곡선"] --> base
    base --> sensor["L4 · 센서 보정과 검증"]
    sensor --> unified["unified.npz + JSON"]
    unified --> test["가중치를 고정하고 과제 평가"]
    cases["참조 영상 26개에서 목표 수동 정의"] --> test
```

</details>

## 3. 비대칭 센서의 삽입 오차 보정

센서 몸체와 손잡이의 중심 차이를 관측해 삽입 위치를 보정합니다. 이 과정에서는 보정 계수 하나만 바꿉니다.

![비대칭 센서의 삽입 오차 보정](ko/adaptation.png)

[SVG](ko/adaptation.svg) · [`assembly/adapt.py`](../../assembly/adapt.py) · [`results/autonomy/adapt.json`](../../results/autonomy/adapt.json) · [`results/autonomy/suite/report.json`](../../results/autonomy/suite/report.json)

<details><summary>수정 가능한 Mermaid 흐름도</summary>

```mermaid
flowchart TD
    accTitle: 비대칭 센서의 삽입 오차 보정
    accDescr: 센서 몸체와 손잡이의 중심 차이를 관측해 삽입 위치를 보정합니다. 이 과정에서는 보정 계수 하나만 바꿉니다.
    base["base.npz"] --> explore["보정 계수 6개 × 훈련 배치 4개"]
    explore --> select{"유일한 만점 후보"}
    select -->|예| validation["별도 배치 4개에서 전후 비교"]
    select -->|아니요| retain["기존 버전 유지"]
    validation --> check{"4회 모두 성공하고 개선"}
    check -->|아니요| retain
    check -->|예| write["unified.npz"]
    write --> test["가중치 동결 후 10회 시험"]
```

</details>

## 4. 독립 실행과 평가 범위

동일한 가중치로 세 가지 시험을 진행했습니다. 시험마다 입력과 판정 기준이 달라 성공률을 합산하지 않습니다.

![독립 실행과 평가 범위](ko/evaluation.png)

[SVG](ko/evaluation.svg) · [`results/autonomy/independent.json`](../../results/autonomy/independent.json) · [`results/autonomy/friction.json`](../../results/autonomy/friction.json) · [`results/autonomy/dex/report.json`](../../results/autonomy/dex/report.json) · [`Benchmark/autodex/README.md`](../../Benchmark/autodex/README.md)

<details><summary>수정 가능한 Mermaid 흐름도</summary>

```mermaid
flowchart TD
    accTitle: 독립 실행과 평가 범위
    accDescr: 동일한 가중치로 세 가지 시험을 진행했습니다. 시험마다 입력과 판정 기준이 달라 성공률을 합산하지 않습니다.
    weights["unified.npz"] --> minimal["독립 실행 · 한국어 50문장"]
    weights --> friction["24개 과제 × 3배치"]
    weights --> local["A0912 공간 변동 · 4조건"]
    minimal --> done["조작 36 · 거부 12 · 탐색 2"]
    friction --> time["72회 완료 · 120초 이내 51회"]
    local --> result["로컬 240회 성공 · 비공식"]
```

</details>

## SPHEREx 설계 참고자료

[RLWRLD의 RLDX-1 개요도와 아키텍처도](../../README.md#출처)는 화면 구성의 참고 자료입니다. p1의 그림에는 이 저장소에서 측정한 관측값과 시뮬레이션 장면을 사용했습니다.

세 논문의 도식에서 입력과 출력, 병렬 처리, 보정과 검증의 배치를 참고했습니다. 아래의 [L0–L4 정의](../../architecture/learning_math.md#4-spherex에서-가져온-데이터-처리-원칙)는 p1의 로봇 데이터에 맞춘 것입니다.

- [The SPHEREx Sky Simulator · Fig. 1](https://arxiv.org/abs/2505.24856v1) — 관측 입력, 시뮬레이터 모듈, 산출물을 분리했습니다.
- [The SPHEREx Satellite Mission · Fig. 14](https://arxiv.org/abs/2511.02985v2) — 처리 단계마다 남는 자료를 표시했습니다.
- [The SPHEREx Image and Spectrophotometry Processing Pipeline · Fig. 1](https://arxiv.org/abs/2511.15823v2) — 병렬 입력과 보정 경로를 구분했습니다.

| 단계 | p1 산출물 | 확인 기준 |
|---|---|---|
| L0 | 단팔 RGB-D와 양팔 RGB, 관절 상태, 행동 | 시연별 출처와 원본 보존 |
| L1 | 10 Hz 단팔과 25 Hz 양팔 에피소드 | 시각, 프레임 순서, 에피소드 경계 |
| L2 | 학습에 사용할 수 있는 관측과 행동 | 단팔 깊이와 관절 한계, 양팔 시드와 첫 영상의 중복, 배열 차원과 해시 |
| L3 | 학습용 LeRobot v3 두 세트와 `base.npz` | 에피소드 단위로 학습 분할과 프레임 수 확인 |
| L4 | 보정 검증 기록, `unified.npz`, 시행별 시험표 | 검증 배치에서 개선 후 가중치 고정, 별도 시험과 실패 원인 기록 |

학습 시연은 MuJoCo에서 생성했습니다. `task/` 참조 영상은 [과제 정의](../../assembly/transfer_cases.py)에 사용했습니다. 실행기는 미리 정의한 과제 이름과 목표 관계를 사용합니다. 동작 학습에는 참조 영상을 쓰지 않았습니다.

## 그림 다시 만들기

저장소에 포함된 [관측 기록](samples/evidence.json), 검증 로그와 프레임으로 그림을 다시 그릴 수 있습니다. [plates.cjs](plates.cjs)가 처음 두 그림을 구성하고 [render.cjs](render.cjs)가 PNG, SVG, PDF와 Mermaid 문서를 만듭니다. Node.js, Chromium, Ubuntu Sans와 Noto Sans KR을 설치한 뒤 이 디렉터리에서 실행하세요.

```bash
npm ci
CHROME_BIN="$(command -v chromium)" node render.cjs
```

관측값까지 새로 추출하려면 모델과 시연을 복원하고 저장소 루트에서 [학습 환경](../../README.md#학습-재현)으로 `python -m scripts.diagram_samples`를 실행한 뒤 다시 렌더링하세요. [추출 코드](../../scripts/diagram_samples.py)는 두 시연의 해시와 두 시뮬레이션의 성공 여부를 검사합니다. 과제 27과 38의 종료 장면은 [과제 갤러리](../tasks/ko.md)에서 가져옵니다.
