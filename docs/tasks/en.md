# Multiple Loops · Replays for all 26 reference clips

[Home](../../README.en.md) · [한국어](ko.md) · [Trial log](../../results/autonomy/friction.json) · [Task definitions](../../assembly/transfer_cases.py)

The middle column shows **the robot in MuJoCo**. We manually transcribed the colour and layout relations from each reference. The controller used Korean commands and simulated camera observations. Camera paths and metric poses differ from the source videos.

We replayed layout `39205` and matched each result to its archived log. Each animation samples 109 poses at accelerated speed. Durations are simulated time. Counts cover baseline `0`, development layout `8167` and additional layout `39205`.

**72/72 completed across 24 tasks, 51/72 within 120 seconds.** Cases 41 and W0 have no pass condition and are excluded.

## Reproduce one trial

```bash
bash scripts/offline_autonomy.sh -m scripts.assemble '큐브로 4단 탑을 만들어 줘' --index 39205
bash scripts/offline_autonomy.sh -m scripts.task_gallery --out rerun/gallery 02
```

Omit `02` in the last command to render every case. Use the exact Korean prompt shown under each case. English titles describe the task.

## 01 · Swap four cubes

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 51.68 s

`네 큐브를 교차로 재배치해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![01 Swap four cubes · Start](01/start.jpg) | ![01 Swap four cubes · Simulation](01/run.webp) | ![01 Swap four cubes · End](01/end.jpg) |

[Reference · 01_4cube_rearrangement_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/01_4cube_rearrangement_60fps.mp4) · [Replay log](01/trial.json) · [WebP](01/run.webp)

## 02 · Build a four-level tower

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 48.80 s

`큐브로 4단 탑을 만들어 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![02 Build a four-level tower · Start](02/start.jpg) | ![02 Build a four-level tower · Simulation](02/run.webp) | ![02 Build a four-level tower · End](02/end.jpg) |

[Reference · 02_4cube_stacking_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/02_4cube_stacking_60fps.mp4) · [Replay log](02/trial.json) · [WebP](02/run.webp)

## 03 · Separate dense two-level stacks

**3/3 completed · 0/3 within 120 s** · Layout 39205 · 155.36 s

`밀집된 2단 더미를 나눠 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![03 Separate dense two-level stacks · Start](03/start.jpg) | ![03 Separate dense two-level stacks · Simulation](03/run.webp) | ![03 Separate dense two-level stacks · End](03/end.jpg) |

[Reference · 03_8cube_T4_rearrangement_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/03_8cube_T4_rearrangement_60fps.mp4) · [Replay log](03/trial.json) · [WebP](03/run.webp)

## 04 · Build four two-level towers

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 108.84 s

`2단 탑 네 쌍을 쌓아 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![04 Build four two-level towers · Start](04/start.jpg) | ![04 Build four two-level towers · Simulation](04/run.webp) | ![04 Build four two-level towers · End](04/end.jpg) |

[Reference · 04_8cube_T5_stacking_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/04_8cube_T5_stacking_60fps.mp4) · [Replay log](04/trial.json) · [WebP](04/run.webp)

## 06 · Solve the 4 × 6 button puzzle

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 15.20 s

`4×6 퍼즐을 24회 눌러 풀어 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![06 Solve the 4 × 6 button puzzle · Start](06/start.jpg) | ![06 Solve the 4 × 6 button puzzle · Simulation](06/run.webp) | ![06 Solve the 4 × 6 button puzzle · End](06/end.jpg) |

[Reference · 06_puzzle4x6_T5_24press_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/06_puzzle4x6_T5_24press_60fps.mp4) · [Replay log](06/trial.json) · [WebP](06/run.webp)

## 07 · Line up ten cubes

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 72.36 s

`큐브 10개를 열에 맞춰 옮겨 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![07 Line up ten cubes · Start](07/start.jpg) | ![07 Line up ten cubes · Simulation](07/run.webp) | ![07 Line up ten cubes · End](07/end.jpg) |

[Reference · 07_zeroshot_10cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/07_zeroshot_10cube_60fps.mp4) · [Replay log](07/trial.json) · [WebP](07/run.webp)

## 08 · Recover after a lateral disturbance

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 66.04 s

`외력으로 흐트러진 블록을 다시 배치해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![08 Recover after a lateral disturbance · Start](08/start.jpg) | ![08 Recover after a lateral disturbance · Simulation](08/run.webp) | ![08 Recover after a lateral disturbance · End](08/end.jpg) |

[Reference · 08_handpoke_recovery_8cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/08_handpoke_recovery_8cube_60fps.mp4) · [Replay log](08/trial.json) · [WebP](08/run.webp)

## 12 · Arrange twelve cubes into a smile

**3/3 completed · 0/3 within 120 s** · Layout 39205 · 136.20 s

`큐브 12개로 웃는 얼굴을 그려 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![12 Arrange twelve cubes into a smile · Start](12/start.jpg) | ![12 Arrange twelve cubes into a smile · Simulation](12/run.webp) | ![12 Arrange twelve cubes into a smile · End](12/end.jpg) |

[Reference · 12_zeroshot_smiley_12cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/12_zeroshot_smiley_12cube_60fps.mp4) · [Replay log](12/trial.json) · [WebP](12/run.webp)

## 14 · Rearrange a twelve-cube grid

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 71.12 s

`12개 큐브의 격자 배치를 바꿔 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![14 Rearrange a twelve-cube grid · Start](14/start.jpg) | ![14 Rearrange a twelve-cube grid · Simulation](14/run.webp) | ![14 Rearrange a twelve-cube grid · End](14/end.jpg) |

[Reference · 14_zeroshot_12cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/14_zeroshot_12cube_60fps.mp4) · [Replay log](14/trial.json) · [WebP](14/run.webp)

## 15 · Rearrange a sixteen-cube grid

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 74.28 s

`16개 큐브의 격자 배치를 바꿔 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![15 Rearrange a sixteen-cube grid · Start](15/start.jpg) | ![15 Rearrange a sixteen-cube grid · Simulation](15/run.webp) | ![15 Rearrange a sixteen-cube grid · End](15/end.jpg) |

[Reference · 15_zeroshot_16cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/15_zeroshot_16cube_60fps.mp4) · [Replay log](15/trial.json) · [WebP](15/run.webp)

## 16 · Build twin three-level towers

**3/3 completed · 0/3 within 120 s** · Layout 39205 · 120.80 s

`블록으로 3단 쌍둥이 탑을 만들어 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![16 Build twin three-level towers · Start](16/start.jpg) | ![16 Build twin three-level towers · Simulation](16/run.webp) | ![16 Build twin three-level towers · End](16/end.jpg) |

[Reference · 16_zeroshot_8cube_twin_3towers_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/16_zeroshot_8cube_twin_3towers_60fps.mp4) · [Replay log](16/trial.json) · [WebP](16/run.webp)

## 17 · Build a 3–2–2–1 staircase

**3/3 completed · 0/3 within 120 s** · Layout 39205 · 129.12 s

`큐브를 3·2·2·1 계단으로 쌓아 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![17 Build a 3–2–2–1 staircase · Start](17/start.jpg) | ![17 Build a 3–2–2–1 staircase · Simulation](17/run.webp) | ![17 Build a 3–2–2–1 staircase · End](17/end.jpg) |

[Reference · 17_zeroshot_8cube_staircase_3221_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/17_zeroshot_8cube_staircase_3221_60fps.mp4) · [Replay log](17/trial.json) · [WebP](17/run.webp)

## 18 · Arrange eight cubes in three columns

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 89.12 s

`큐브 8개로 3열 패턴을 만들어 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![18 Arrange eight cubes in three columns · Start](18/start.jpg) | ![18 Arrange eight cubes in three columns · Simulation](18/run.webp) | ![18 Arrange eight cubes in three columns · End](18/end.jpg) |

[Reference · 18_8cube_T2_rearrangement_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/18_8cube_T2_rearrangement_60fps.mp4) · [Replay log](18/trial.json) · [WebP](18/run.webp)

## 19 · Stagger eight cubes

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 88.52 s

`8개 큐브를 엇갈림 무늬로 배치해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![19 Stagger eight cubes · Start](19/start.jpg) | ![19 Stagger eight cubes · Simulation](19/run.webp) | ![19 Stagger eight cubes · End](19/end.jpg) |

[Reference · 19_8cube_T3_rearrangement_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/19_8cube_T3_rearrangement_60fps.mp4) · [Replay log](19/trial.json) · [WebP](19/run.webp)

## 20 · Sort sixteen shuffled cubes

**3/3 completed · 0/3 within 120 s** · Layout 39205 · 205.08 s

`16개 무작위 배치를 정리해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![20 Sort sixteen shuffled cubes · Start](20/start.jpg) | ![20 Sort sixteen shuffled cubes · Simulation](20/run.webp) | ![20 Sort sixteen shuffled cubes · End](20/end.jpg) |

[Reference · 20_16cube_full_scramble_T2_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/20_16cube_full_scramble_T2_60fps.mp4) · [Replay log](20/trial.json) · [WebP](20/run.webp)

## 24 · Move all sixteen cubes to different slots

**3/3 completed · 0/3 within 120 s** · Layout 39205 · 204.28 s

`큐브 16개 전 위치를 교환해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![24 Move all sixteen cubes to different slots · Start](24/start.jpg) | ![24 Move all sixteen cubes to different slots · Simulation](24/run.webp) | ![24 Move all sixteen cubes to different slots · End](24/end.jpg) |

[Reference · 24_honest_failure_16cube_T3_derangement_720p30.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/24_honest_failure_16cube_T3_derangement_720p30.mp4) · [Replay log](24/trial.json) · [WebP](24/run.webp)

## 27 · Build a 3–2–1 brick pyramid

**3/3 completed · 0/3 within 120 s** · Layout 39205 · 149.08 s

`큐브로 3층 피라미드를 만들어 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![27 Build a 3–2–1 brick pyramid · Start](27/start.jpg) | ![27 Build a 3–2–1 brick pyramid · Simulation](27/run.webp) | ![27 Build a 3–2–1 brick pyramid · End](27/end.jpg) |

[Reference · 27_zeroshot_8cube_brick_pyramid_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/27_zeroshot_8cube_brick_pyramid_60fps.mp4) · [Replay log](27/trial.json) · [WebP](27/run.webp)

## 32 · Change lateral spacing

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 24.72 s

`큐브 4개의 좌우 간격을 조정해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![32 Change lateral spacing · Start](32/start.jpg) | ![32 Change lateral spacing · Simulation](32/run.webp) | ![32 Change lateral spacing · End](32/end.jpg) |

[Reference · 32_4cube_T1_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/32_4cube_T1_60fps.mp4) · [Replay log](32/trial.json) · [WebP](32/run.webp)

## 33 · Move four cubes inward

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 38.04 s

`큐브 4개를 안쪽으로 옮겨 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![33 Move four cubes inward · Start](33/start.jpg) | ![33 Move four cubes inward · Simulation](33/run.webp) | ![33 Move four cubes inward · End](33/end.jpg) |

[Reference · 33_4cube_T2_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/33_4cube_T2_60fps.mp4) · [Replay log](33/trial.json) · [WebP](33/run.webp)

## 34 · Separate stacked cubes

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 47.52 s

`쌓인 큐브 4개를 따로 놓아 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![34 Separate stacked cubes · Start](34/start.jpg) | ![34 Separate stacked cubes · Simulation](34/run.webp) | ![34 Separate stacked cubes · End](34/end.jpg) |

[Reference · 34_4cube_T3_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/34_4cube_T3_60fps.mp4) · [Replay log](34/trial.json) · [WebP](34/run.webp)

## 35 · Leave gaps in an eight-cube pattern

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 53.16 s

`8개 큐브로 빈칸 패턴을 만들어 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![35 Leave gaps in an eight-cube pattern · Start](35/start.jpg) | ![35 Leave gaps in an eight-cube pattern · Simulation](35/run.webp) | ![35 Leave gaps in an eight-cube pattern · End](35/end.jpg) |

[Reference · 35_8cube_T1_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/35_8cube_T1_60fps.mp4) · [Replay log](35/trial.json) · [WebP](35/run.webp)

## 36 · Match a mixed-colour button pattern

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 15.40 s

`4×6 혼합색 퍼즐을 맞춰 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![36 Match a mixed-colour button pattern · Start](36/start.jpg) | ![36 Match a mixed-colour button pattern · Simulation](36/run.webp) | ![36 Match a mixed-colour button pattern · End](36/end.jpg) |

[Reference · 36_puzzle4x6_T1_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/36_puzzle4x6_T1_60fps.mp4) · [Replay log](36/trial.json) · [WebP](36/run.webp)

## 37 · Invert every button colour

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 18.04 s

`4×6 퍼즐의 색을 전체 반전해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![37 Invert every button colour · Start](37/start.jpg) | ![37 Invert every button colour · Simulation](37/run.webp) | ![37 Invert every button colour · End](37/end.jpg) |

[Reference · 37_puzzle4x6_T2_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/37_puzzle4x6_T2_60fps.mp4) · [Replay log](37/trial.json) · [WebP](37/run.webp)

## 38 · Match the diagonal button pattern

**3/3 completed · 3/3 within 120 s** · Layout 39205 · 19.16 s

`4×6 퍼즐을 대각선 형태로 맞춰 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![38 Match the diagonal button pattern · Start](38/start.jpg) | ![38 Match the diagonal button pattern · Simulation](38/run.webp) | ![38 Match the diagonal button pattern · End](38/end.jpg) |

[Reference · 38_puzzle4x6_T3_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/38_puzzle4x6_T3_60fps.mp4) · [Replay log](38/trial.json) · [WebP](38/run.webp)

## 41 · Explore button presses

**Exploratory · unscored** · Layout 39205 · 31.00 s

`버튼 자유 누르기를 실행해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![41 Explore button presses · Start](41/start.jpg) | ![41 Explore button presses · Simulation](41/run.webp) | ![41 Explore button presses · End](41/end.jpg) |

[Reference · 41_random_play_puzzle4x6_15s.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/41_random_play_puzzle4x6_15s.mp4) · [Replay log](41/trial.json) · [WebP](41/run.webp)

## W0 · Compare candidate paths

**Exploratory · unscored** · Layout 39205 · 111.36 s

`경로 후보를 서로 비교해 줘`

| Start | Simulation | End |
|:---:|:---:|:---:|
| ![W0 Compare candidate paths · Start](W0/start.jpg) | ![W0 Compare candidate paths · Simulation](W0/run.webp) | ![W0 Compare candidate paths · End](W0/end.jpg) |

[Reference · W0_planning_trails.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/W0_planning_trails.mp4) · [Replay log](W0/trial.json) · [WebP](W0/run.webp)
