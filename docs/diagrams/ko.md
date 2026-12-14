# p1 · 시스템 도해

[English](en.md) · [발표용 PDF](p1-ko.pdf) · [처음으로](../../README.md)

## 1. 자율 조립 시스템 구조

한국어 지시를 해석한 뒤 작업에 맞는 제어기를 선택합니다. 세 경로 모두 AprilTag 없이 MuJoCo에서 실행됩니다.

![자율 조립 시스템 구조](ko/architecture.png)

[SVG](ko/architecture.svg) · [`scripts/assemble.py`](../../scripts/assemble.py) · [`assembly/autonomous.py`](../../assembly/autonomous.py) · [`assembly/unified_model.py`](../../assembly/unified_model.py) · [`scripts/friction.py`](../../scripts/friction.py)

<details><summary>수정 가능한 Mermaid 흐름도</summary>

```mermaid
flowchart TD
    accTitle: 자율 조립 시스템 구조
    accDescr: 한국어 지시를 해석한 뒤 작업에 맞는 제어기를 선택합니다. 세 경로 모두 AprilTag 없이 MuJoCo에서 실행됩니다.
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
```

</details>

## 2. 전문가 시연에서 정책까지

단팔과 양팔의 관측·행동을 에피소드별로 저장하고, 서로 다른 제어 주기를 유지한 채 학습합니다.

![전문가 시연에서 정책까지](ko/pipeline.png)

[SVG](ko/pipeline.svg) · [`assembly/unified_train.py`](../../assembly/unified_train.py) · [`runs/autonomy/unified.json`](https://huggingface.co/sel0000/p1/blob/main/runs/autonomy/unified.json) · [`results/campaign/lerobot.json`](../../results/campaign/lerobot.json) · [`results/campaign/lerobot_pair.json`](../../results/campaign/lerobot_pair.json)

<details><summary>수정 가능한 Mermaid 흐름도</summary>

```mermaid
flowchart TD
    accTitle: 전문가 시연에서 정책까지
    accDescr: 단팔과 양팔의 관측·행동을 에피소드별로 저장하고, 서로 다른 제어 주기를 유지한 채 학습합니다.
    single["단팔 시연 48개"] --> table["LeRobot v3 · 4,272 × 7D"]
    dual["양팔 시연 96개"] --> pair["LeRobot v3 · 43,104 × 14D"]
    table --> basis["공통 궤적 기저"]
    pair --> poly["팔별 다항 회귀"]
    basis --> base["base.npz"]
    poly --> base
    language["한국어 학습 예문과 동작 시간 곡선"] --> base
    base --> sensor["센서 보정과 검증"]
    sensor --> unified["unified.npz + JSON"]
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

## 그림 다시 만들기

모델 파일을 복원한 뒤 이 디렉터리에서 아래 명령을 실행합니다. Chromium과 Noto Sans KR 글꼴이 필요합니다.

```bash
npm ci
CHROME_BIN="$(command -v chromium)" node render.cjs
```

원본은 [render.cjs](render.cjs)에 있습니다. 정적 그림은 GitHub에서 바로 열 수 있습니다. Mermaid 11.12.2의 밝은 테마와 어두운 테마에서 흐름도를 검사합니다.
