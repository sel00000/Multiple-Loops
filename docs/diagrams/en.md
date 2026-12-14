# p1 · System diagrams

[한국어](ko.md) · [Presentation PDF](p1-en.pdf) · [Home](../../README.en.md)

## 1. Model architecture

p1 routes Korean commands to three controllers. Single-arm assembly and cube handling use feedback. Paired insertion uses only the initial observation.

<a href="en/architecture.png"><picture><source media="(max-width: 740px)" srcset="en/architecture-mobile.png"><img width="100%" src="en/architecture.png" alt="Model architecture"></picture></a>

The executive uses character n-grams of lengths 1 through 4 to estimate intent. A separate single-arm classifier with 64 hidden units distinguishes seven part types and checks them against depth observations. The arm stops on disagreement. The [goal planner](../../scripts/goal_assembly.py) replans after each placement for count-only goals.

[SVG](en/architecture.svg) · [`scripts/assemble.py`](../../scripts/assemble.py) · [`assembly/autonomous.py`](../../assembly/autonomous.py) · [`assembly/unified_model.py`](../../assembly/unified_model.py) · [`scripts/friction.py`](../../scripts/friction.py)

<details><summary>Editable Mermaid flowchart</summary>

```mermaid
flowchart TD
    accTitle: Model architecture
    accDescr: p1 routes Korean commands to three controllers. Single-arm assembly and cube handling use feedback. Paired insertion uses only the initial observation.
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
    ik -.-> table
    plan -.-> cases
```

</details>

## 2. Data pipeline

Each rig retains its own sampling rate. p1 combines the fitted policies, validates a sensor correction and freezes the weights for evaluation.

<a href="en/pipeline.png"><picture><source media="(max-width: 740px)" srcset="en/pipeline-mobile.png"><img width="100%" src="en/pipeline.png" alt="Data pipeline"></picture></a>

The RGB frames come from single-arm solar panel episode 24 and paired insertion episode 0. Dots mark these frames in order. J1 is the measured first joint angle, using arm 1 for the pair. The two plots use different scales.

[SVG](en/pipeline.svg) · [`assembly/unified_train.py`](../../assembly/unified_train.py) · [`runs/autonomy/unified.json`](https://huggingface.co/sel0000/p1/blob/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy/unified.json) · [`results/campaign/lerobot.json`](../../results/campaign/lerobot.json) · [`results/campaign/lerobot_pair.json`](../../results/campaign/lerobot_pair.json)

<details><summary>Editable Mermaid flowchart</summary>

```mermaid
flowchart TD
    accTitle: Data pipeline
    accDescr: Each rig retains its own sampling rate. p1 combines the fitted policies, validates a sensor correction and freezes the weights for evaluation.
    single["L0 · 48 single-arm demos"] --> t1["L1 · 10 Hz"]
    dual["L0 · 96 dual-arm demos"] --> p1["L1 · 25 Hz"]
    t1 --> t2["L2 · Depth and joint limits"]
    p1 --> p2["L2 · Check for duplicate seeds and frames"]
    t2 --> table["L3 · LeRobot v3 · 4,272 × 7D"]
    p2 --> pair["L3 · LeRobot v3 · 43,104 × 14D"]
    table --> basis["Trajectory basis"]
    pair --> poly["Per-arm regressors"]
    basis --> base["base.npz"]
    poly --> base
    language["Korean prompt corpus and timing curves"] --> base
    base --> sensor["L4 · Sensor correction and validation"]
    sensor --> unified["unified.npz + JSON"]
    unified --> test["Run tasks with frozen weights"]
    cases["Goals transcribed from 26 clips"] --> test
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

## SPHEREx design references

The [RLDX-1 overview and architecture figures by RLWRLD](../../README.en.md#sources-and-credits) inspired the layout. The figures here use observations and simulation frames from p1.

Three SPHEREx figures informed the layout of inputs, outputs, parallel paths and calibration. The [L0–L4 definitions](../../architecture/learning_math.md#4-spherex에서-가져온-데이터-처리-원칙) below are specific to p1 robot data.

- [The SPHEREx Sky Simulator · Fig. 1](https://arxiv.org/abs/2505.24856v1) — Separate inputs, simulation modules and outputs.
- [The SPHEREx Satellite Mission · Fig. 14](https://arxiv.org/abs/2511.02985v2) — Identify the products retained at each processing level.
- [The SPHEREx Image and Spectrophotometry Processing Pipeline · Fig. 1](https://arxiv.org/abs/2511.15823v2) — Distinguish parallel data sources and calibration paths.

| Level | p1 output | Check |
|---|---|---|
| L0 | Single-arm RGB-D, paired RGB, joint states and actions | Preserve each original and its source |
| L1 | Episodes at 10 Hz and 25 Hz | Timestamps, frame order and episode boundaries |
| L2 | Observations and actions ready for fitting | Depth and joint limits for the single arm, duplicate seeds and first frames for the pair, array shapes and hashes |
| L3 | Two LeRobot v3 training sets and `base.npz` | Training split and frame counts by episode |
| L4 | Calibration trials, `unified.npz` and test records | Require improvement on validation, freeze weights and log separate tests and failures |

MuJoCo generated the training demonstrations. We transcribed the `task/` reference clips into [task definitions](../../assembly/transfer_cases.py). The runtime uses known task names and goal relations. The clips did not train the motion policies.

## Rebuilding the figures

Rebuild from the included [observations](samples/evidence.json), frames and trial logs. [plates.cjs](plates.cjs) lays out the first two figures. [render.cjs](render.cjs) exports PNG, SVG, PDF and Mermaid. Run from this directory with Node.js, Chromium, Ubuntu Sans and Noto Sans KR.

```bash
npm ci
CHROME_BIN="$(command -v chromium)" node render.cjs
```

To refresh the observations, restore the model and demos and run `python -m scripts.diagram_samples` from the repository root in the [training environment](../../README.en.md#reproduce-training), then render again. The [collector](../../scripts/diagram_samples.py) checks two expert episode hashes and two successful simulation runs. Final frames for tasks 27 and 38 come from the [task gallery](../tasks/en.md).
