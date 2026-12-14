<div align="center">

# p1

[한국어](README.md) · [English](README.en.md)

[![Hugging Face Model](docs/badges/model.svg)](https://huggingface.co/sel0000/p1)
[![Hugging Face Dataset](docs/badges/data.svg)](https://huggingface.co/datasets/sel0000/p1)
[![26 tasks](docs/badges/tasks.svg)](docs/tasks/en.md)
[![Results PDF](docs/badges/report.svg)](results/autonomy/A0912-autonomy.pdf)

<a href="results/autonomy/A0912-autonomous.mp4"><img src="docs/overview.webp" width="100%" alt="p1 assembles satellite parts and inserts two blocks with a pair of arms"></a>

[39-second video](results/autonomy/A0912-autonomous.mp4) · [Model architecture](#model-architecture) · [Data pipeline](#data-pipeline) · [PDF](docs/diagrams/p1-en.pdf) · [All task replays](docs/tasks/en.md)

</div>

**p1** is a Korean-instruction assembly model for the Doosan A0912 and Robotiq 2F-85. A table-mounted arm places a satellite body, solar panel and connector in sequence. A V-frame pair inserts two blocks simultaneously and handles cube and button tasks.

**MuJoCo 4.1.0 simulation** uses a single set of runtime weights. The default controller runs without Astra, external APIs, AprilTags or teleoperation. The animations on this page show accelerated simulation runs.

## Model architecture

A Korean instruction selects **single-arm assembly, paired insertion, or cube and button handling**. Dashed lines mark paths that use a new camera observation after motion.

<p align="center"><a href="docs/diagrams/en/architecture.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/en/architecture-mobile.png">
    <img width="100%" src="docs/diagrams/en/architecture.png" alt="Korean instructions and frozen weights select single-arm assembly, paired insertion, or cube and button control">
  </picture>
</a></p>

**A · Single-arm assembly**　The executive proposes an action. A separate neural network matches Korean text to a part in the RGB-D observation. When both policies select the same part, inverse kinematics converts a learned trajectory to joint commands. For count-only goals, p1 replans after each placement.

**B · Paired insertion**　Each arm uses the initial RGB view and joint state to predict 449 commands in one pass. The controller checks both blocks after release.

**C · Cubes and buttons**　A geometric planner compares the current scene with a target pattern to order moves or presses. The gripper holds cubes by friction.

The default model combines compact learned policies with geometric planning. It does not stack multiple large VLAs. OpenDM, PocketDP3, ACT and UMI belong to [separate experiments](CAMPAIGN.md).

[Vector figure](docs/diagrams/en/architecture.svg) · [Portrait view](docs/diagrams/en/architecture-mobile.png) · [Runtime](scripts/assemble.py) · [Controller details](docs/diagrams/en.md#1-model-architecture)

## Data pipeline

The LeRobot v3 training sets contain **144 demonstrations and 47,376 frames**. The curves show measured joint 1 angles. Each dot marks a frame in the camera sequence above it.

<p align="center"><a href="docs/diagrams/en/pipeline.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/en/pipeline-mobile.png">
    <img width="100%" src="docs/diagrams/en/pipeline.png" alt="Two expert recordings and joint traces pass through alignment, quality checks, LeRobot training, sensor calibration and separate testing">
  </picture>
</a></p>

The single arm contributes eight trials for each of six skills. The two arms contribute 96 paired insertions. Korean examples train separate intent and part classifiers. The system saves `unified.npz` after validating a grasp correction for an asymmetric sensor on separate layouts.

The 26 reference videos in `task/` define evaluation goals and are excluded from the 144 training episodes. [The SPHEREx design notes](docs/diagrams/en.md#spherex-design-references) explain the outputs and checks at levels L0–L4.

[Vector figure](docs/diagrams/en/pipeline.svg) · [Portrait view](docs/diagrams/en/pipeline-mobile.png) · [Observation data](docs/diagrams/samples/evidence.json) · [Sensor correction](docs/diagrams/en/adaptation.png) · [Reproduce training](#reproduce-training)

## p1 on the task collection

We manually transcribed colour, layout and stacking relations from 26 reference videos. The clips below show **p1 running on layout `39205`**. Each gallery entry links separately to the original reference.

| **02** · Build a four-level tower | **08** · Recover after a lateral disturbance | **12** · Arrange twelve cubes into a smile |
|:---:|:---:|:---:|
| [![Build a four-level tower](docs/tasks/02/run.webp)](docs/tasks/02/trial.json) | [![Recover after a lateral disturbance](docs/tasks/08/run.webp)](docs/tasks/08/trial.json) | [![Arrange twelve cubes into a smile](docs/tasks/12/run.webp)](docs/tasks/12/trial.json) |
| 48.80 s · completed | 66.04 s · completed | 136.20 s · completed |

| **27** · Build a 3–2–1 brick pyramid | **24** · Move all sixteen cubes to different slots | **38** · Match the diagonal button pattern |
|:---:|:---:|:---:|
| [![Build a 3–2–1 brick pyramid](docs/tasks/27/run.webp)](docs/tasks/27/trial.json) | [![Move all sixteen cubes to different slots](docs/tasks/24/run.webp)](docs/tasks/24/trial.json) | [![Match the diagonal button pattern](docs/tasks/38/run.webp)](docs/tasks/38/trial.json) |
| 149.08 s · completed | 204.28 s · completed | 19.16 s · completed |

**[Start, replay, end and log for all 26 cases](docs/tasks/en.md)** · All 72 scored trials finished across three layouts. 51 finished within 120 simulated seconds. Regrasping and extended transport contributed to the other 21 exceeding that threshold.

<details><summary>Expand results for all 26 tasks</summary>

| ID | Task and replay | Completed | Within 120 s | Layout 39205 |
|---|---|---:|---:|---:|
| 01 | [Swap four cubes](docs/tasks/01/run.webp) | 3/3 | 3/3 | [51.68 s](docs/tasks/01/trial.json) |
| 02 | [Build a four-level tower](docs/tasks/02/run.webp) | 3/3 | 3/3 | [48.80 s](docs/tasks/02/trial.json) |
| 03 | [Separate dense two-level stacks](docs/tasks/03/run.webp) | 3/3 | 0/3 | [155.36 s](docs/tasks/03/trial.json) |
| 04 | [Build four two-level towers](docs/tasks/04/run.webp) | 3/3 | 3/3 | [108.84 s](docs/tasks/04/trial.json) |
| 06 | [Solve the 4 × 6 button puzzle](docs/tasks/06/run.webp) | 3/3 | 3/3 | [15.20 s](docs/tasks/06/trial.json) |
| 07 | [Line up ten cubes](docs/tasks/07/run.webp) | 3/3 | 3/3 | [72.36 s](docs/tasks/07/trial.json) |
| 08 | [Recover after a lateral disturbance](docs/tasks/08/run.webp) | 3/3 | 3/3 | [66.04 s](docs/tasks/08/trial.json) |
| 12 | [Arrange twelve cubes into a smile](docs/tasks/12/run.webp) | 3/3 | 0/3 | [136.20 s](docs/tasks/12/trial.json) |
| 14 | [Rearrange a twelve-cube grid](docs/tasks/14/run.webp) | 3/3 | 3/3 | [71.12 s](docs/tasks/14/trial.json) |
| 15 | [Rearrange a sixteen-cube grid](docs/tasks/15/run.webp) | 3/3 | 3/3 | [74.28 s](docs/tasks/15/trial.json) |
| 16 | [Build twin three-level towers](docs/tasks/16/run.webp) | 3/3 | 0/3 | [120.80 s](docs/tasks/16/trial.json) |
| 17 | [Build a 3–2–2–1 staircase](docs/tasks/17/run.webp) | 3/3 | 0/3 | [129.12 s](docs/tasks/17/trial.json) |
| 18 | [Arrange eight cubes in three columns](docs/tasks/18/run.webp) | 3/3 | 3/3 | [89.12 s](docs/tasks/18/trial.json) |
| 19 | [Stagger eight cubes](docs/tasks/19/run.webp) | 3/3 | 3/3 | [88.52 s](docs/tasks/19/trial.json) |
| 20 | [Sort sixteen shuffled cubes](docs/tasks/20/run.webp) | 3/3 | 0/3 | [205.08 s](docs/tasks/20/trial.json) |
| 24 | [Move all sixteen cubes to different slots](docs/tasks/24/run.webp) | 3/3 | 0/3 | [204.28 s](docs/tasks/24/trial.json) |
| 27 | [Build a 3–2–1 brick pyramid](docs/tasks/27/run.webp) | 3/3 | 0/3 | [149.08 s](docs/tasks/27/trial.json) |
| 32 | [Change lateral spacing](docs/tasks/32/run.webp) | 3/3 | 3/3 | [24.72 s](docs/tasks/32/trial.json) |
| 33 | [Move four cubes inward](docs/tasks/33/run.webp) | 3/3 | 3/3 | [38.04 s](docs/tasks/33/trial.json) |
| 34 | [Separate stacked cubes](docs/tasks/34/run.webp) | 3/3 | 3/3 | [47.52 s](docs/tasks/34/trial.json) |
| 35 | [Leave gaps in an eight-cube pattern](docs/tasks/35/run.webp) | 3/3 | 3/3 | [53.16 s](docs/tasks/35/trial.json) |
| 36 | [Match a mixed-colour button pattern](docs/tasks/36/run.webp) | 3/3 | 3/3 | [15.40 s](docs/tasks/36/trial.json) |
| 37 | [Invert every button colour](docs/tasks/37/run.webp) | 3/3 | 3/3 | [18.04 s](docs/tasks/37/trial.json) |
| 38 | [Match the diagonal button pattern](docs/tasks/38/run.webp) | 3/3 | 3/3 | [19.16 s](docs/tasks/38/trial.json) |
| 41 | [Explore button presses](docs/tasks/41/run.webp) | Unscored | — | [31.00 s](docs/tasks/41/trial.json) |
| W0 | [Compare candidate paths](docs/tasks/W0/run.webp) | Unscored | — | [111.36 s](docs/tasks/W0/trial.json) |

Layout `0` is the baseline, `8167` was used in development, and `39205` is an additional layout. Cases 41 and W0 are exploratory. Object poses and camera paths differ from the original clips.

</details>

## Evaluation results

Some tasks appear in multiple experiments. Results are reported separately.

| Test | Result | Conditions |
|---|---:|---|
| [Isolated run](results/autonomy/independent.json) | 36/36 | Korean action prompts. Two explorations excluded |
| [Invalid instructions](results/autonomy/independent.json) | 12/12 | Refused before issuing commands |
| [Single arm](results/autonomy/suite/report.json) | 70/70 | 7 skills × 10 layouts |
| [Sequential assembly](results/autonomy/suite/report.json) | 20/20 | 4 orders × 5 layouts |
| [V-frame pair](results/autonomy/suite/report.json) | 10/10 | Simultaneous insertion of two blocks |
| [Three-part planning](results/autonomy/novel/report.json) | 35/35 | All three-part subsets of seven parts |
| [External goals](results/autonomy/novel/unassisted.json) | 3/3 | Independent scoring of new RGB-D goals |
| [Sensor correction](results/autonomy/suite/report.json) | 0/10 → 10/10 | Paired held-out layouts |
| [Task reconstructions](results/autonomy/friction.json) | 72/72 | 51/72 within 120 seconds |
| [A0912 spatial transfer](results/autonomy/dex/report.json) | 240/240 | Transferred m1 and m2 spatial conditions |

> **Scope**　The spatial study transfers frozen DexBench layouts to square-peg and connector insertion on A0912. Different robots, objects and success criteria preclude reporting an official DexBench score. [Protocol](Benchmark/autodex/README.md) · [Evaluation diagram](docs/diagrams/en/evaluation.png)

## Model checkpoints and datasets

GitHub hosts code and evidence. Hugging Face hosts the weights and data. The [manifest](release/p1.json) pins both revisions and the SHA-256 of each file.

| Download group | Contents | Size |
|---|---|---:|
| [`runtime`](https://huggingface.co/sel0000/p1/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy) | Runtime `unified.npz` and JSON | 0.93 MB |
| [`training`](https://huggingface.co/sel0000/p1/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy) | Pre-adaptation model and timing curves | 1.11 MB |
| [`legacy`](https://huggingface.co/sel0000/p1/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/table) | PocketDP3, ACT, intent head and earlier models | 16.93 MB |
| [`demos`](https://huggingface.co/datasets/sel0000/p1/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/runs) | Two LeRobot v3 training sets | 614.91 MB |
| [`task`](https://huggingface.co/datasets/sel0000/p1/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task) | 26 original reference videos | 105.82 MB |
| [`extra`](https://huggingface.co/datasets/sel0000/p1/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/runs) | Raw episodes and supplementary traces | 271.27 MB |

## Quick start

Use Linux x86-64 or WSL Ubuntu with Python 3.11, `uv`, GitHub CLI, EGL and `libseccomp.so.2`. Both services require read access to these private repositories. Skip login steps when already authenticated.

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

The default download fetches only `runtime`. The demo then runs offline. For a graphical view on a desktop or WSLg, run `bash scripts/autonomous_demo.sh view`.

## Inference and verification

Change the Korean command or layout index to try a different trial. `--verify` checks 240 archived rows. Use `--replay --jobs 4` to rerun the physics.

```bash
bash scripts/offline_autonomy.sh -m scripts.assemble '작업대의 부품 세 개를 모두 조립해 줘' --world examples/autonomy/power.json
bash scripts/offline_autonomy.sh -m scripts.assemble '외력으로 흐트러진 블록을 다시 배치해 줘' --index 39205
bash scripts/offline_autonomy.sh -m Benchmark.autodex --verify
```

A full restore downloads about 1.01 GB and writes the reference clips to `../task` beside the checkout. A conflicting local file stops the restore. The following commands check all files and the archived suite.

```bash
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_p1.py all
.venv/bin/python scripts/fetch_p1.py --check all
bash scripts/offline_autonomy.sh -m assembly.autonomy_eval --verify
```

## Reproduce training

After a full restore, use a separate training environment and write new checkpoints to a fresh directory.

```bash
uv venv --python 3.11 .venv-train
uv pip install --python .venv-train/bin/python -r scripts/requirements-dm05.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-train/bin/python -m assembly.unified_train --output rerun/base.npz
bash scripts/offline_autonomy.sh -m assembly.adapt --source rerun/base.npz --output rerun/unified.npz --jobs 4
cmp rerun/unified.npz runs/autonomy/unified.npz
```

## Documentation and limitations

The controller assumes calibrated cameras, known part colours and shapes, and a limited Korean grammar. Hardware performance and arbitrary unseen assembly tasks remain untested. Real deployment requires measuring lighting, friction, occlusion, control timing and camera latency.

- [Architecture and data flow](docs/diagrams/en.md) · [English PDF](docs/diagrams/p1-en.pdf) · [한국어 PDF](docs/diagrams/p1-ko.pdf)
- [Runtime, success criteria and failure analysis in Korean](AUTONOMY.md) · [Design criteria](architecture/autonomy-spec.md)
- [Earlier experiments](README_CAMPAIGN.md) · [PocketDP3, OpenDM, ACT, UMI and sim-to-real notes](CAMPAIGN.md)

## Acknowledgments

See the component notices for [Doosan](models/doosan-robot2/LICENSE), [Robotiq 2F-85](models/mujoco_menagerie/robotiq_2f85/LICENSE), [OreSat](models/oresat_1u/README.md) and [DexBench](Benchmark/DexBench-main/NOTICE).

---

**Author: Kyung-Bo Kim**
