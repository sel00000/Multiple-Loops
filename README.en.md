<div align="center">

<picture>
  <source media="(max-width: 640px)" srcset="docs/banners/telepix-en-mobile.webp">
  <img src="docs/banners/telepix-en.webp" width="100%" alt="TelePIX Co., Ltd. · Fellowship Project (Robotics &amp; Physical AI Engineer)">
</picture>

<h1>Multiple Loops</h1>

<p><strong>Robotic satellite assembly<br>from Korean instructions</strong></p>
<p>A0912 · 2F-85 · MuJoCo 4.1.0</p>

<p>
  <a href="https://github.com/sel00000">Kyung-Bo Kim</a>
  &middot; TelePIX Fellowship
</p>

<p>
  <a href="https://huggingface.co/sel0000/Multiple-Loops"><img src="docs/badges/model.svg" width="130" alt="Hugging Face Model"></a>
  <a href="https://huggingface.co/datasets/sel0000/Multiple-Loops"><img src="docs/badges/data.svg" width="143" alt="Hugging Face Dataset"></a>
  <a href="docs/tasks/en.md"><img src="docs/badges/tasks.svg" width="72" alt="26 task replays"></a>
  <a href="results/autonomy/A0912-autonomy.pdf"><img src="docs/badges/report.svg" width="89" alt="Results PDF"></a>
</p>

<p>
  <a href="#demo">Demo</a> &middot;
  <a href="#simulation-environment">System</a> &middot;
  <a href="#installation"><strong>Install</strong></a> &middot;
  <a href="#data">Data</a> &middot;
  <a href="#training">Train</a><br>
  <a href="#evaluation">Evaluate</a> &middot;
  <a href="#method">Method</a> &middot;
  <a href="#results">Results</a> &middot;
  <a href="README.md">한국어</a>
</p>

</div>

## News

- **2026-12-15**　The [model weights](https://huggingface.co/sel0000/Multiple-Loops), [144 LeRobot demonstrations](https://huggingface.co/datasets/sel0000/Multiple-Loops) and [26 evaluation clips](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/main/task) are public. All downloads work without signing in.

## Demo

<p align="center">
  <a href="results/autonomy/A0912-autonomous.mp4"><img src="docs/overview.webp" width="100%" alt="One arm places three satellite components in sequence. Two arms in a V frame then insert two blocks simultaneously in MuJoCo."></a>
</p>
<p align="center">
  <a href="results/autonomy/A0912-autonomous.mp4">39-second video</a> &nbsp;&middot;&nbsp;
  <a href="docs/tasks/en.md">All 26 task replays</a> &nbsp;&middot;&nbsp;
  <a href="docs/diagrams/Multiple-Loops-en.pdf">System diagrams PDF</a>
</p>

> **“위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘.”**
>
> “Fit the satellite body, mount the solar panel, then insert the connector.”

In the first scene, a Doosan A0912 arm with a Robotiq 2F-85 gripper places the three parts into separate fixtures on the same worktable. In the second, two arms in a V frame each lift a block and insert them simultaneously. The preview shows accelerated simulation footage.

## Why Multiple Loops?

When the instruction specifies only a count, such as “assemble all three parts on the table,” the robot has to decide what to move first. Each placement changes what the camera sees. **When should the controller look again, and when can it execute an entire sequence from the first observation?**

- **Single-arm assembly** checks each placement and replans the remaining sequence.
- **Cube rearrangement** compares the scene with the goal after each move. In [task 08](docs/tasks/08/run.webp), the controller finds a cube displaced by a push and returns it to its slot.
- **Paired insertion** predicts 449 commands per arm from the initial RGB frame and joint positions. Both arms execute open loop. The controller checks the seating of both blocks after release.

<p align="center">
  <strong>144 expert demonstrations</strong> &nbsp;&middot;&nbsp;
  <strong>47,376 frames</strong> &nbsp;&middot;&nbsp;
  <strong>0.93 MB runtime download</strong>
</p>

## Results and models at a glance

| Question | MuJoCo result | Model and evidence |
|---|---|---|
| Can the controller execute valid commands and reject invalid ones? | **36/36** completed, **12/12** rejected | [Runtime weights](https://huggingface.co/sel0000/Multiple-Loops/tree/main/runs/autonomy) · [Responses](results/autonomy/independent.json) |
| Does correcting the sensor grasp help? | **0/10 → 10/10** on the same held-out layouts | [Calibration](results/autonomy/adapt.json) · [Test record](results/autonomy/suite/report.json) |
| Can it reach the goals from the clips across three layouts? | **72/72** completed, **51/72** within 120 s | [Trial log](results/autonomy/friction.json) · [Scoring](#results) |

## Implementation and reproduction

### Simulation environment

We ran the [single-arm and dual-arm demos](scripts/autonomous_demo.sh) headlessly on the PC below. **The CPU handled MuJoCo physics, policy inference and camera rendering.**

| Component | Test system |
|---|---|
| Host OS | Windows 11 Pro 25H2 |
| CPU | Intel Core i5-13400 · 10 cores, 16 threads |
| Memory | 32 GB installed · about 15.5 GiB visible to WSL 2 |
| GPU | NVIDIA GeForce RTX 4060 · 8 GB VRAM |
| Linux environment | WSL 2 · Ubuntu 26.04.1 LTS (x86-64) |
| Runtime | Python 3.11.18 · MuJoCo 4.1.0 · NumPy 2.4.5 |
| [Headless rendering](scripts/offline_autonomy.sh) | EGL · Mesa 26.0.8 · llvmpipe |

We used the RTX 4060 for the [optional OpenDM DM0.5 check of Korean instructions](results/autonomy/dm05-triplet.json). The default demos run without a GPU.

<a id="quick-start"></a>

### Installation

Use Git, [uv](https://docs.astral.sh/uv/), EGL and `libseccomp.so.2` on **Linux x86-64 or WSL Ubuntu**. These commands create a Python 3.11 environment, install [MuJoCo 4.1.0 and the runtime dependencies](scripts/requirements-autonomy.txt), then run both demos on the CPU.

```bash
git clone https://github.com/sel00000/Multiple-Loops.git
cd Multiple-Loops
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r scripts/requirements-autonomy.txt
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_multiple_loops.py
.venv/bin/python scripts/fetch_multiple_loops.py --check
bash scripts/autonomous_demo.sh --headless
```

Look for `"success": true` in both JSON reports.

| Demo | `rig` | `steps` | Expected motion |
|---|---|---:|---|
| Single arm | `A0912_table` | 321 | Satellite body → solar panel → connector |
| Dual arm | `A0912_V` | 449 | Insert both blocks simultaneously, then open the grippers |

The default download contains `unified.npz` and `unified.json`. The demos run offline after setup. For a graphical view on a desktop or WSLg, run `bash scripts/autonomous_demo.sh view`.

### Data

Run the remaining commands from `Multiple-Loops/`. The [downloader](scripts/fetch_multiple_loops.py) fetches missing files and verifies the [pinned revisions and SHA-256 digests](release/multiple-loops.json). It stops if an existing file has different contents.

```text
Multiple-Loops/
├── runs/autonomy/         unified.npz, unified.json, base.npz, base.json
├── runs/table/lerobot/    48 single-arm demonstrations
├── runs/fit/lerobot/      96 dual-arm demonstrations
└── results/earth_dual/    dual.npz
task/                      26 reference clips
VLA/                       PocketDP3, OpenDM
```

| Goal | `fetch_multiple_loops.py` arguments | Files |
|---|---|---|
| [Run the demos](#installation) | None | Runtime weights and metadata |
| [Reproduce training](#training) | `training demos` | Base model, timing curves and LeRobot demonstrations |
| [Verify the archived suite](#evaluation) | `training task` | Base model and 26 reference videos |
| [Restore everything](#checkpoints) | `all` | 399 public files and 85 source files for earlier experiments |

### Smoke tests

Ask the controller to choose the order for three parts. Then run the cube recovery task on layout `39205`. The controller accepts Korean commands.

```bash
bash scripts/offline_autonomy.sh -m scripts.assemble \
  '작업대의 부품 세 개를 모두 조립해 줘' --world examples/autonomy/power.json
bash scripts/offline_autonomy.sh -m scripts.assemble \
  '외력으로 흐트러진 블록을 다시 배치해 줘' --index 39205
```

`--world` specifies the parts on the worktable and `--index` selects the layout. Expect `satellite_join → panel_mount → part_fit` in the first plan and `case:08` in the second. Append `--out trial.json` to save observations and actions to a new file. See the [instruction set](Benchmark/challenge.json) for more examples.

<a id="reproduce-training"></a>

### Training

#### 1. Fit the base model

Fetch 48 single-arm and 96 dual-arm demonstrations. Install the training dependencies in a separate environment. Choose unused output filenames under `rerun/`.

```bash
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_multiple_loops.py training demos
.venv/bin/python scripts/fetch_multiple_loops.py --check training demos
uv venv --python 3.11 .venv-train
uv pip install --python .venv-train/bin/python -r scripts/requirements-dm05.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-train/bin/python -m assembly.unified_train --output rerun/base.npz
```

#### 2. Calibrate the off-centre sensor grasp

The controller measures the offset between the sensor housing and its handle. It tests six correction gains on four training layouts, then checks the only gain that succeeds on all four against four separate validation layouts.

```bash
bash scripts/offline_autonomy.sh -m assembly.adapt \
  --source rerun/base.npz --output rerun/unified.npz --jobs 4
cmp rerun/unified.npz runs/autonomy/unified.npz
```

A silent `cmp` with exit code 0 means the new checkpoint matches the published weights byte for byte. [Training code](assembly/unified_train.py) · [Calibration code](assembly/adapt.py) · [Calibration results](docs/diagrams/en/adaptation.png)

### Evaluation

| Check | Command | Extra downloads |
|---|---|---|
| Validate 240 archived A0912 spatial trials and scores | `Benchmark.autodex --verify` | None |
| Rerun the physics for all 240 trials | `Benchmark.autodex --replay --jobs 4` | None |
| Verify the main suite and the reference clip hashes | `assembly.autonomy_eval --verify` | `training task` |

```bash
# Check the spatial trial records
bash scripts/offline_autonomy.sh -m Benchmark.autodex --verify

# Optional · rerun all 240 spatial trials
bash scripts/offline_autonomy.sh -m Benchmark.autodex --replay --jobs 4

# Check the main suite and reference clips
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_multiple_loops.py training task
bash scripts/offline_autonomy.sh -m assembly.autonomy_eval --verify
```

`--verify` checks the saved records. `--replay` runs the simulation again and can expose differences in floating-point arithmetic. [Success criteria](AUTONOMY.md) · [A0912 adaptation](Benchmark/autodex/README.md)

<a id="checkpoints"></a>

### Model checkpoints and datasets

Every download includes `runtime`. Each size below counts only the files assigned to that group.

| Download group | Contents | Size |
|---|---|---:|
| [`runtime`](https://huggingface.co/sel0000/Multiple-Loops/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy) | Runtime `unified.npz` and JSON | 0.93 MB |
| [`training`](https://huggingface.co/sel0000/Multiple-Loops/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/autonomy) | Pre-adaptation model and timing curves | 1.11 MB |
| [`legacy`](https://huggingface.co/sel0000/Multiple-Loops/tree/39807518ffb9a3d039f3ee73e5c10e0bc4167a19/runs/table) | PocketDP3, ACT, intent head and earlier models | 16.93 MB |
| [`demos`](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/runs) | Two LeRobot v3 training sets | 614.91 MB |
| [`task`](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task) | 26 original reference videos | 105.82 MB |
| [`extra`](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/runs) | Raw episodes and supplementary traces | 271.27 MB |

A full restore downloads about 1.01 GB from Hugging Face and the [pinned PocketDP3 and OpenDM sources](release/vla.json) from GitHub. The second command checks all files offline.

```bash
uv run --no-project --python 3.11 --with huggingface_hub==1.33.0 python scripts/fetch_multiple_loops.py all
.venv/bin/python scripts/fetch_multiple_loops.py --check all
```

<details>
<summary>Earlier AprilTag demos and the optional OpenDM check</summary>

After a full restore and training environment setup, run the earlier single- and dual-arm demos together.

```bash
ASSEMBLY_PYTHON="$PWD/.venv-train/bin/python" bash scripts/demo.sh both --headless
```

Both earlier demos use AprilTags. The [OpenDM instruction check](README_CAMPAIGN.md) requires a BF16-capable CUDA GPU and about 11 GB of [Dexmal DM0.5 weights](https://huggingface.co/Dexmal/DM05/tree/5cd18734814abb075a9ccfd9ad6d16777b5cf10e). Download the weights separately with `.venv-train/bin/python -m assembly.dm05`.

</details>

## Method

### Model architecture

The [entry point](scripts/assemble.py) selects one of three controllers from the Korean instruction. Dashed arrows show where the controller takes another camera observation after motion.

<p align="center"><a href="docs/diagrams/en/architecture.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/en/architecture-mobile.png">
    <img width="100%" src="docs/diagrams/en/architecture.png" alt="Korean instructions and frozen weights select single-arm assembly, paired insertion, or cube and button control">
  </picture>
</a></p>

| Controller | Observation and decision | Action |
|---|---|---|
| A · Single arm | The action policy and a separate network that matches Korean text to RGB-D observations must select the same part. | Convert the learned path to joint commands using inverse kinematics and verify each placement. |
| B · Paired insertion | Locate both blocks and sockets in the initial RGB image. | Predict both trajectories from those detections and the initial joint states, then execute at 25 Hz. |
| C · Cubes and buttons | Compare the current scene with the target to choose the next cube or button. | Grip cubes by friction and check supports and obstacles again after each move. |

The default demo runs without an external API, teleoperation or AprilTags. [OpenDM, PocketDP3, ACT and UMI](CAMPAIGN.md) belong to separate experiments.

[Vector figure](docs/diagrams/en/architecture.svg) · [Portrait view](docs/diagrams/en/architecture-mobile.png) · [Controller details](docs/diagrams/en.md#1-model-architecture)

#### Feedback loop design

In the proposed design, **a failed placement triggers replanning and a successful one gives the planner a procedure to reuse.** When an operator corrects a motion through UMI, Live Imitation updates the action policy. VLA 1–4 label four roles in the vision-language-action system.

<p align="center"><a href="docs/diagrams/en/feedback-loops.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/en/feedback-loops-mobile.png">
    <img width="100%" src="docs/diagrams/en/feedback-loops.png" alt="Proposed feedback paths. Visual failures and stored successes inform planning at VLA 2. UMI corrections reach PocketDP3 through Live Imitation.">
  </picture>
</a></p>

[Vector figure](docs/diagrams/en/feedback-loops.svg) · [Replanning in the demo](scripts/goal_assembly.py) · [Skill selection on validation trials](assembly/experience.py)

#### Single-arm control and training

In the earlier single-arm experiments, `guided` mode **compared the positions predicted by a task-specific PocketDP3 policy and a small trajectory model**. The arm stopped if the predictions differed by more than 60 mm. When the target height was below 310 mm and the predictions were less than 25 mm apart, the smaller model refined the position. PocketDP3 controlled the gripper opening throughout.

<p align="center"><a href="docs/diagrams/en/single-arm-experiments.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/en/single-arm-experiments-mobile.png">
    <img width="100%" src="docs/diagrams/en/single-arm-experiments.png" alt="Approved commands use RGB-D localisation and two motion predictions before execution in MuJoCo. An operator can take over through UMI when the system abstains.">
  </picture>
</a></p>

In `operate` mode, an operator can take over through UMI if OpenDM DM0.5 abstains. ACT learns from successful manual demonstrations. In a separate `live` session, Live Imitation learns only from the intervals when an operator took over during a successful episode.

[Vector figure](docs/diagrams/en/single-arm-experiments.svg) · [Position correction](assembly/grounded.py) · [UMI and training instructions](README_CAMPAIGN.md#사람의-개입과-act)

### Data pipeline

The two setups use different control rates, so each has its own LeRobot v3 dataset. The curves show the measured angle of the first joint. Each dot marks the capture time of a frame shown above it.

<p align="center"><a href="docs/diagrams/en/pipeline.png">
  <picture>
    <source media="(max-width: 740px)" srcset="docs/diagrams/en/pipeline-mobile.png">
    <img width="100%" src="docs/diagrams/en/pipeline.png" alt="Two expert recordings and joint traces pass through alignment, quality checks, LeRobot training, sensor calibration and separate testing">
  </picture>
</a></p>

| Setup | Expert demonstrations | Control rate | Frames |
|---|---:|---:|---:|
| [Single arm](results/campaign/lerobot.json) | 6 skills × 8 trials | 10 Hz | 4,272 |
| [V-frame pair](results/campaign/lerobot_pair.json) | 96 paired insertions | 25 Hz | 43,104 |

Korean examples train separate intent and part classifiers. We manually transcribed colours, layouts and stacking order from 26 reference videos into [evaluation goals](assembly/transfer_cases.py). The 144 motion training episodes exclude those videos.

[Vector figure](docs/diagrams/en/pipeline.svg) · [Portrait view](docs/diagrams/en/pipeline-mobile.png) · [Recorded samples](docs/diagrams/samples/evidence.json) · [Processing levels L0–L4](docs/diagrams/en.md#spherex-design-references)

## Results

### Evaluation results

All measurements come from **MuJoCo simulation**. Some tests share scenarios, so the table reports each experiment separately.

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

> **Scope**　The local test applies the m1 and m2 spatial conditions from DexBench v1 to square-peg and connector insertion with the A0912. The robot, objects and success criteria differ from the official benchmark. The 240 trials measure this local adaptation only. [Protocol](Benchmark/autodex/README.md) · [Evaluation diagram](docs/diagrams/en/evaluation.png)

### Replays for the 26 reference clips

The controller completed **72 of 72 trials** for 24 scored tasks across three layouts. It finished 51 within 120 simulated seconds. Regrasping and longer moves contributed to the other 21 exceeding that threshold. Select any replay below to open its trial record for layout `39205`.

| **02** · Four-level tower | **08** · Recover after a push | **12** · Twelve-cube smile |
|:---:|:---:|:---:|
| [![Four-level tower](docs/tasks/02/run.webp)](docs/tasks/02/trial.json) | [![Recover after a push](docs/tasks/08/run.webp)](docs/tasks/08/trial.json) | [![Twelve-cube smile](docs/tasks/12/run.webp)](docs/tasks/12/trial.json) |
| 48.80 s · completed | 66.04 s · completed | 136.20 s · completed |

| **27** · Brick pyramid | **24** · Swap all 16 cubes | **38** · Diagonal pattern |
|:---:|:---:|:---:|
| [![Brick pyramid](docs/tasks/27/run.webp)](docs/tasks/27/trial.json) | [![Swap all 16 cubes](docs/tasks/24/run.webp)](docs/tasks/24/trial.json) | [![Diagonal pattern](docs/tasks/38/run.webp)](docs/tasks/38/trial.json) |
| 149.08 s · completed | 204.28 s · completed | 19.16 s · completed |

[Start, replay and final frames](docs/tasks/en.md) · [26 original clips](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/main/task) · [Full log](results/autonomy/friction.json)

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

## Limitations and documentation

The controller assumes calibrated cameras, known part colours and shapes, and a limited Korean grammar. The single arm places parts in separate fixtures on the same table. The experiments do not test mechanical fastening or electrical contact on a flight unit, physical A0912 performance or generalisation to unknown parts.

- [Sources and credits](#sources-and-credits) · [System diagrams](docs/diagrams/en.md) · [English PDF](docs/diagrams/Multiple-Loops-en.pdf) · [한국어 PDF](docs/diagrams/Multiple-Loops-ko.pdf)
- [Isolated execution and failure analysis](AUTONOMY.md) · [Experiment design](architecture/autonomy-spec.md)
- [Earlier experiments](README_CAMPAIGN.md) · [Hardware transfer notes](CAMPAIGN.md)

## Sources and credits

Multiple Loops builds on the [dual-arm experiments](README_4.0.1.md) in [Assembly-AI-VLA](https://github.com/sel00000/Assembly-AI-VLA). The project covers [planning from Korean instructions](assembly/mission.py), [unified policy training](assembly/unified_train.py), [sensor offset correction](assembly/adapt.py) and [evaluation in simulation](assembly/autonomy_eval.py).

### Simulation and data

| Source | Use in Multiple Loops |
|---|---|
| [Google DeepMind · MuJoCo](https://github.com/google-deepmind/mujoco) | [Physics simulation and camera rendering](assembly/workcell.py) |
| [Doosan Robotics · A0912](https://github.com/DoosanRobotics/doosan-robot2/tree/8a17c43590f30ed21b229fa9beb0047e66def641/dsr_description2) · [License](models/doosan-robot2/LICENSE) | The [robot builder](assembly/robot_model.py) combines the manufacturer's URDF and STL meshes with the gripper. |
| [MuJoCo Menagerie · Robotiq 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/robotiq_2f85) · [License](models/mujoco_menagerie/robotiq_2f85/LICENSE) | Gripper geometry, joints and actuation in the [assembled model](models/a0912_2f85_from_urdf.xml). |
| Portland State Aerospace Society · [OreSat Structure](https://github.com/oresat/oresat-structure/tree/4c02299f908e8b60afd23ca562b4ec418d51ce56) · [Solar Hardware](https://github.com/oresat/oresat-solar-hardware/tree/2be97dc431706d57386c4c4c96ae98f98445a45f/solar-module-1u-gaas) | The 1U frame and panel geometry come from these designs. See the [original files, physical assumptions and license](models/oresat_1u/README.md). |
| [Hugging Face · LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) | We wrote and read back [48 single-arm](assembly/lerobot_data.py) and [96 dual-arm](assembly/fit_lerobot.py) expert episodes generated in MuJoCo. |
| [26 project reference clips](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task) | We transcribed colours and spatial goals into [evaluation tasks](assembly/transfer_cases.py). Motion training excluded these clips. |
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

- **SPHEREx**　[Crill et al., Sky Simulator, Fig. 1](https://arxiv.org/abs/2505.24856v1) informed the separation of inputs and outputs. [Bock et al., Satellite Mission, Fig. 14](https://arxiv.org/abs/2511.02985v2) informed the products retained at each level. [Akeson et al., Processing Pipeline, Fig. 1](https://arxiv.org/abs/2511.15823v2) informed the parallel calibration paths. We defined the [L0–L4 robot records and checks](docs/diagrams/en.md#spherex-design-references) for Multiple Loops.

## Author

**[Kyung-Bo Kim](https://github.com/sel00000)**
