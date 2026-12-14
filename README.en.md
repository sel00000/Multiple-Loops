<div align="center">

# p1

[한국어](README.md) · [English](README.en.md)

[![Hugging Face Model](docs/badges/model.svg)](https://huggingface.co/sel0000/p1)
[![Hugging Face Dataset](docs/badges/data.svg)](https://huggingface.co/datasets/sel0000/p1)
[![26 tasks](docs/badges/tasks.svg)](docs/tasks/en.md)
[![Results PDF](docs/badges/report.svg)](results/autonomy/A0912-autonomy.pdf)

<a href="results/autonomy/A0912-autonomous.mp4"><img src="docs/overview.webp" width="100%" alt="p1 assembles satellite parts and inserts two blocks with a pair of arms"></a>

[39-second video](results/autonomy/A0912-autonomous.mp4) · [Model architecture](#model-architecture) · [Data pipeline](#data-pipeline) · [PDF](docs/diagrams/p1-en.pdf) · [All task replays](docs/tasks/en.md) · [Sources](#sources-and-credits)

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

A full restore retrieves about 1.01 GB from Hugging Face and the earlier experiment sources from GitHub. Clips go to `../task` and external code to `../VLA` beside the checkout. A conflicting local file stops the restore. The following commands check all files and the archived suite.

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

## Restore the earlier experiments

`all` and `legacy` also restore 85 [pinned PocketDP3 and OpenDM files](release/vla.json) from GitHub into `../VLA`. Use `--check` to verify each file offline. With the training environment above, run both earlier demos using the following command.

```bash
ASSEMBLY_PYTHON="$PWD/.venv-train/bin/python" bash scripts/demo.sh both --headless
```

These two demos use AprilTag. The optional [OpenDM instruction check](README_CAMPAIGN.md) needs a BF16-capable CUDA GPU and about 11 GB of [Dexmal DM0.5 weights](https://huggingface.co/Dexmal/DM05/tree/5cd18734814abb075a9ccfd9ad6d16777b5cf10e). Download them separately with `.venv-train/bin/python -m assembly.dm05`.

## Documentation and limitations

The controller assumes calibrated cameras, known part colours and shapes, and a limited Korean grammar. Hardware performance and arbitrary unseen assembly tasks remain untested. Real deployment requires measuring lighting, friction, occlusion, control timing and camera latency.

- [Architecture and data flow](docs/diagrams/en.md) · [English PDF](docs/diagrams/p1-en.pdf) · [한국어 PDF](docs/diagrams/p1-ko.pdf)
- [Runtime, success criteria and failure analysis in Korean](AUTONOMY.md) · [Design criteria](architecture/autonomy-spec.md)
- [Earlier experiments](README_CAMPAIGN.md) · [PocketDP3, OpenDM, ACT, UMI and sim-to-real notes](CAMPAIGN.md)

## Sources and credits

p1 builds on the [dual-arm experiments](README_4.0.1.md) in [Assembly-AI-VLA](https://github.com/sel00000/Assembly-AI-VLA). The p1 implementation covers [planning from Korean instructions](assembly/mission.py), [unified policy training](assembly/unified_train.py), [sensor offset correction](assembly/adapt.py) and [evaluation in simulation](assembly/autonomy_eval.py).

### Simulation and data

| Source | How p1 uses it |
|---|---|
| [Google DeepMind · MuJoCo](https://github.com/google-deepmind/mujoco) | [Physics simulation and camera rendering](assembly/workcell.py) |
| [Doosan Robotics · A0912](https://github.com/DoosanRobotics/doosan-robot2/tree/8a17c43590f30ed21b229fa9beb0047e66def641/dsr_description2) · [License](models/doosan-robot2/LICENSE) | The [robot builder](assembly/robot_model.py) combines the manufacturer's URDF and STL meshes with the gripper. |
| [MuJoCo Menagerie · Robotiq 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/robotiq_2f85) · [License](models/mujoco_menagerie/robotiq_2f85/LICENSE) | Gripper geometry, joints and actuation in the [assembled model](models/a0912_2f85_from_urdf.xml). |
| Portland State Aerospace Society · [OreSat Structure](https://github.com/oresat/oresat-structure/tree/4c02299f908e8b60afd23ca562b4ec418d51ce56) · [Solar Hardware](https://github.com/oresat/oresat-solar-hardware/tree/2be97dc431706d57386c4c4c96ae98f98445a45f/solar-module-1u-gaas) | The 1U frame and panel geometry come from these designs. See the [original files, physical assumptions and license](models/oresat_1u/README.md). |
| [Hugging Face · LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) | We wrote and read back [48 single-arm](assembly/lerobot_data.py) and [96 dual-arm](assembly/fit_lerobot.py) expert episodes generated in MuJoCo. |
| [26 project reference clips](https://huggingface.co/datasets/sel0000/p1/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task) | We transcribed colours and spatial goals into [evaluation tasks](assembly/transfer_cases.py). Motion training excluded these clips. |
| [RLWRLD · DexBench](https://github.com/RLWRLD/DexBench/tree/dd7630f87bf8ab34a16ee1ab12bf738836060ff8) · [Notice](Benchmark/DexBench-main/NOTICE) · [License](Benchmark/DexBench-main/source/dexbench_arena/LICENSE) | We used the v1 scoring code and transformed m1 and m2 spatial conditions. The 240 trials measure local performance under the [A0912 adaptation](Benchmark/autodex/README.md). |

### Learning methods and optional experiments

| Paper or implementation | What we adapted |
|---|---|
| [Experience-time Scaling and the Dawn of Post-weight Robotics](https://experience-time-scaling.github.io/) | [Three candidate policies](assembly/experience.py) share validation layouts. The first failed stage and full-task outcome inform skill reuse. See the [practice records](results/campaign/records). |
| Muppidi et al. · [Live Imitation](https://arxiv.org/abs/2612.16126v1) · [Code](https://github.com/Aneeshers/live-imitation) | [Learning from interventions](assembly/live_model.py) and [updating weights during execution](assembly/live_learning.py). A script supplied the interventions in the [square-peg experiment](results/campaign/live-test.json). |
| Ze et al. · [DP3](https://arxiv.org/abs/2403.03954v7) · Zhang et al. · [PocketDP3](https://arxiv.org/abs/2601.22018) · [Code](https://github.com/jhz1192/PocketDP3/tree/5e20a58f102848daf6014e64df6517787b464ee2) | The earlier single-arm experiment [trained PocketDP3](assembly/learning.py) on 3D point clouds. |
| Dexmal · [OpenDM](https://github.com/dexmal/opendm/tree/03f799120d425ead51d9482bb1da950b6dabade9) · [DM0.5 weights](https://huggingface.co/Dexmal/DM05/tree/5cd18734814abb075a9ccfd9ad6d16777b5cf10e) | We trained an [intent classifier](assembly/dm05_intent.py) on frozen image and language features. The optional `--dm05` flag [checks requests for six skills](assembly/mission_dm.py). |
| Zhao et al. · [ACT](https://arxiv.org/abs/2304.13705) · Chi et al. · [UMI](https://arxiv.org/abs/2402.10329) | We implemented a [compact ACT-style action chunk predictor](assembly/learning.py) and a [pose and grip interface for simulation](assembly/remote.py). A physical UMI needs a device driver. |
| [AprilRobotics · AprilTag](https://github.com/AprilRobotics/apriltag#pose-estimation) · [OpenCV](https://github.com/opencv/opencv) | An [earlier ranging experiment](assembly/apriltag.py) combined 36h11 tags with depth images. The default demo runs without markers. |

### Data processing and figure design

- **SPHEREx**　[Crill et al., Sky Simulator, Fig. 1](https://arxiv.org/abs/2505.24856v1) informed the separation of inputs and outputs. [Bock et al., Satellite Mission, Fig. 14](https://arxiv.org/abs/2511.02985v2) informed the products retained at each level. [Akeson et al., Processing Pipeline, Fig. 1](https://arxiv.org/abs/2511.15823v2) informed the parallel calibration paths. We defined the [L0–L4 robot records and checks](docs/diagrams/en.md#spherex-design-references) for p1.
- **RLWRLD · RLDX-1**　The [original README](https://github.com/RLWRLD/RLDX-1/tree/b9f6130e553031bdbfae20d5663782ded01aebd3), [overview](https://github.com/RLWRLD/RLDX-1/blob/b9f6130e553031bdbfae20d5663782ded01aebd3/assets/rldx_overview.png) and [architecture figure](https://github.com/RLWRLD/RLDX-1/blob/b9f6130e553031bdbfae20d5663782ded01aebd3/assets/overview_architecture.png) inspired the page layout and visual grouping. We used [p1 observations and trial logs](docs/diagrams/samples/evidence.json) to [draw the figures](docs/diagrams/plates.cjs). The project uses no RLDX-1 weights or benchmark scores.

---

**Author: Kyung-Bo Kim**
