# p1 · System diagrams

[한국어](ko.md) · [Presentation PDF](p1-en.pdf) · [Home](../../README.en.md)

## 1. Assembly system architecture

A Korean instruction selects one of three controllers. All three run in MuJoCo without AprilTags.

![Assembly system architecture](en/architecture.png)

[SVG](en/architecture.svg) · [`scripts/assemble.py`](../../scripts/assemble.py) · [`assembly/autonomous.py`](../../assembly/autonomous.py) · [`assembly/unified_model.py`](../../assembly/unified_model.py) · [`scripts/friction.py`](../../scripts/friction.py)

<details><summary>Editable Mermaid flowchart</summary>

```mermaid
flowchart TD
    accTitle: Assembly system architecture
    accDescr: A Korean instruction selects one of three controllers. All three run in MuJoCo without AprilTags.
    command["Korean command"] --> dispatch["scripts.assemble"]
    weights["unified.npz + JSON"] --> dispatch
    dispatch --> table["Single arm · RGB-D · policy agreement"]
    dispatch --> pair["Dual arms · first RGB and joints"]
    dispatch --> cases["Cubes and buttons · goal and scene"]
    table --> ik["IK · 10 Hz · re-observe"]
    pair --> bc["Imitation · 25 Hz · open loop"]
    cases --> plan["Friction grasp or press"]
    ik --> score["Physical scoring"]
    bc --> score
    plan --> score
```

</details>

## 2. From demonstrations to a policy

The two robots keep their own observation formats and control rates throughout training.

![From demonstrations to a policy](en/pipeline.png)

[SVG](en/pipeline.svg) · [`assembly/unified_train.py`](../../assembly/unified_train.py) · [`runs/autonomy/unified.json`](https://huggingface.co/sel0000/p1/blob/main/runs/autonomy/unified.json) · [`results/campaign/lerobot.json`](../../results/campaign/lerobot.json) · [`results/campaign/lerobot_pair.json`](../../results/campaign/lerobot_pair.json)

<details><summary>Editable Mermaid flowchart</summary>

```mermaid
flowchart TD
    accTitle: From demonstrations to a policy
    accDescr: The two robots keep their own observation formats and control rates throughout training.
    single["48 single-arm demos"] --> table["LeRobot v3 · 4,272 × 7D"]
    dual["96 dual-arm demos"] --> pair["LeRobot v3 · 43,104 × 14D"]
    table --> basis["Trajectory basis"]
    pair --> poly["Per-arm regressors"]
    basis --> base["base.npz"]
    poly --> base
    language["Korean prompt corpus and timing curves"] --> base
    base --> sensor["Sensor correction and validation"]
    sensor --> unified["unified.npz + JSON"]
```

</details>

## 3. Correcting an off-centre sensor grasp

The offset between the housing and handle centres shifts the insertion target. Only one gain changes.

![Correcting an off-centre sensor grasp](en/adaptation.png)

[SVG](en/adaptation.svg) · [`assembly/adapt.py`](../../assembly/adapt.py) · [`results/autonomy/adapt.json`](../../results/autonomy/adapt.json) · [`results/autonomy/suite/report.json`](../../results/autonomy/suite/report.json)

<details><summary>Editable Mermaid flowchart</summary>

```mermaid
flowchart TD
    accTitle: Correcting an off-centre sensor grasp
    accDescr: The offset between the housing and handle centres shifts the insertion target. Only one gain changes.
    base["base.npz"] --> explore["6 gains × 4 training layouts"]
    explore --> select{"One perfect candidate"}
    select -->|Yes| validation["Paired comparison on 4 validation layouts"]
    select -->|No| retain["Retain base"]
    validation --> check{"All four pass with improvement"}
    check -->|No| retain
    check -->|Yes| write["unified.npz"]
    write --> test["10 held-out tests with frozen weights"]
```

</details>

## 4. Independent execution and evaluation

The same weights were used in three separate tests. Each test has its own inputs and scoring rules.

![Independent execution and evaluation](en/evaluation.png)

[SVG](en/evaluation.svg) · [`results/autonomy/independent.json`](../../results/autonomy/independent.json) · [`results/autonomy/friction.json`](../../results/autonomy/friction.json) · [`results/autonomy/dex/report.json`](../../results/autonomy/dex/report.json) · [`Benchmark/autodex/README.md`](../../Benchmark/autodex/README.md)

<details><summary>Editable Mermaid flowchart</summary>

```mermaid
flowchart TD
    accTitle: Independent execution and evaluation
    accDescr: The same weights were used in three separate tests. Each test has its own inputs and scoring rules.
    weights["unified.npz"] --> minimal["Isolated run · 50 Korean prompts"]
    weights --> friction["24 tasks × 3 layouts"]
    weights --> local["A0912 spatial test · 4 cells"]
    minimal --> done["36 completed · 12 refused · 2 unscored"]
    friction --> time["72 completed · 51 within 120 s"]
    local --> result["240 local successes · unofficial"]
```

</details>

## Rebuilding the figures

Restore the model first. Run these commands in this directory with Chromium and the Noto Sans KR font installed.

```bash
npm ci
CHROME_BIN="$(command -v chromium)" node render.cjs
```

[render.cjs](render.cjs) contains the figure source. The static figures work without Mermaid. The script checks the flowcharts in Mermaid 11.12.2 with light and dark themes.
