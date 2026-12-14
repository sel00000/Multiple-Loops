# Multiple Loops · 참조 영상 26개에 대응하는 실행 결과

[처음으로](../../README.md) · [English](en.md) · [시행별 기록](../../results/autonomy/friction.json) · [과제 정의](../../assembly/transfer_cases.py)

가운데 열은 **로봇이 MuJoCo에서 실행한 동작**입니다. 참조 영상의 색상과 배치 관계를 수동으로 옮긴 뒤, 한국어 지시와 시뮬레이션 카메라 관측으로 실행했습니다. 원본의 카메라 궤적이나 물체 위치를 그대로 복원하지는 않았습니다.

배치 `39205`의 실행을 다시 기록해 기존 로그와 대조했습니다. 애니메이션은 시간을 압축한 109개 표본입니다. 아래 시간은 시뮬레이션 기준입니다. 성공 횟수는 기준 배치 `0`, 개발에 활용한 `8167`, 추가 배치 `39205`를 합친 값입니다.

**24개 과제에서 72/72 완료, 120초 이내 51/72.** 41과 W0에는 정답 판정이 없어 성공률에서 뺐습니다.

## 같은 명령으로 재실행하기

```bash
bash scripts/offline_autonomy.sh -m scripts.assemble '큐브로 4단 탑을 만들어 줘' --index 39205
bash scripts/offline_autonomy.sh -m scripts.task_gallery --out rerun/gallery 02
```

모든 과제는 마지막 명령에서 `02`를 생략합니다. 아래 한국어 지시를 그대로 사용할 수 있습니다.

## 01 · 4개 교차 재배치

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 51.68 s

`네 큐브를 교차로 재배치해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![01 4개 교차 재배치 · 시작](01/start.jpg) | ![01 4개 교차 재배치 · 시뮬레이션](01/run.webp) | ![01 4개 교차 재배치 · 종료](01/end.jpg) |

[원본 참조 · 01_4cube_rearrangement_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/01_4cube_rearrangement_60fps.mp4) · [재실행 로그](01/trial.json) · [WebP](01/run.webp)

## 02 · 4단 탑

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 48.80 s

`큐브로 4단 탑을 만들어 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![02 4단 탑 · 시작](02/start.jpg) | ![02 4단 탑 · 시뮬레이션](02/run.webp) | ![02 4단 탑 · 종료](02/end.jpg) |

[원본 참조 · 02_4cube_stacking_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/02_4cube_stacking_60fps.mp4) · [재실행 로그](02/trial.json) · [WebP](02/run.webp)

## 03 · 밀집된 2단 더미 분리

**완료 3/3 · 120초 이내 0/3** · 배치 39205 · 155.36 s

`밀집된 2단 더미를 나눠 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![03 밀집된 2단 더미 분리 · 시작](03/start.jpg) | ![03 밀집된 2단 더미 분리 · 시뮬레이션](03/run.webp) | ![03 밀집된 2단 더미 분리 · 종료](03/end.jpg) |

[원본 참조 · 03_8cube_T4_rearrangement_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/03_8cube_T4_rearrangement_60fps.mp4) · [재실행 로그](03/trial.json) · [WebP](03/run.webp)

## 04 · 2단 탑 네 쌍

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 108.84 s

`2단 탑 네 쌍을 쌓아 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![04 2단 탑 네 쌍 · 시작](04/start.jpg) | ![04 2단 탑 네 쌍 · 시뮬레이션](04/run.webp) | ![04 2단 탑 네 쌍 · 종료](04/end.jpg) |

[원본 참조 · 04_8cube_T5_stacking_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/04_8cube_T5_stacking_60fps.mp4) · [재실행 로그](04/trial.json) · [WebP](04/run.webp)

## 06 · 4×6 퍼즐 · 24회

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 15.20 s

`4×6 퍼즐을 24회 눌러 풀어 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![06 4×6 퍼즐 · 24회 · 시작](06/start.jpg) | ![06 4×6 퍼즐 · 24회 · 시뮬레이션](06/run.webp) | ![06 4×6 퍼즐 · 24회 · 종료](06/end.jpg) |

[원본 참조 · 06_puzzle4x6_T5_24press_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/06_puzzle4x6_T5_24press_60fps.mp4) · [재실행 로그](06/trial.json) · [WebP](06/run.webp)

## 07 · 10개 열 재배치

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 72.36 s

`큐브 10개를 열에 맞춰 옮겨 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![07 10개 열 재배치 · 시작](07/start.jpg) | ![07 10개 열 재배치 · 시뮬레이션](07/run.webp) | ![07 10개 열 재배치 · 종료](07/end.jpg) |

[원본 참조 · 07_zeroshot_10cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/07_zeroshot_10cube_60fps.mp4) · [재실행 로그](07/trial.json) · [WebP](07/run.webp)

## 08 · 외력 후 재배치

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 66.04 s

`외력으로 흐트러진 블록을 다시 배치해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![08 외력 후 재배치 · 시작](08/start.jpg) | ![08 외력 후 재배치 · 시뮬레이션](08/run.webp) | ![08 외력 후 재배치 · 종료](08/end.jpg) |

[원본 참조 · 08_handpoke_recovery_8cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/08_handpoke_recovery_8cube_60fps.mp4) · [재실행 로그](08/trial.json) · [WebP](08/run.webp)

## 12 · 12개 웃는 얼굴

**완료 3/3 · 120초 이내 0/3** · 배치 39205 · 136.20 s

`큐브 12개로 웃는 얼굴을 그려 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![12 12개 웃는 얼굴 · 시작](12/start.jpg) | ![12 12개 웃는 얼굴 · 시뮬레이션](12/run.webp) | ![12 12개 웃는 얼굴 · 종료](12/end.jpg) |

[원본 참조 · 12_zeroshot_smiley_12cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/12_zeroshot_smiley_12cube_60fps.mp4) · [재실행 로그](12/trial.json) · [WebP](12/run.webp)

## 14 · 12개 격자 재배치

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 71.12 s

`12개 큐브의 격자 배치를 바꿔 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![14 12개 격자 재배치 · 시작](14/start.jpg) | ![14 12개 격자 재배치 · 시뮬레이션](14/run.webp) | ![14 12개 격자 재배치 · 종료](14/end.jpg) |

[원본 참조 · 14_zeroshot_12cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/14_zeroshot_12cube_60fps.mp4) · [재실행 로그](14/trial.json) · [WebP](14/run.webp)

## 15 · 16개 격자 재배치

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 74.28 s

`16개 큐브의 격자 배치를 바꿔 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![15 16개 격자 재배치 · 시작](15/start.jpg) | ![15 16개 격자 재배치 · 시뮬레이션](15/run.webp) | ![15 16개 격자 재배치 · 종료](15/end.jpg) |

[원본 참조 · 15_zeroshot_16cube_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/15_zeroshot_16cube_60fps.mp4) · [재실행 로그](15/trial.json) · [WebP](15/run.webp)

## 16 · 3단 쌍둥이 탑

**완료 3/3 · 120초 이내 0/3** · 배치 39205 · 120.80 s

`블록으로 3단 쌍둥이 탑을 만들어 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![16 3단 쌍둥이 탑 · 시작](16/start.jpg) | ![16 3단 쌍둥이 탑 · 시뮬레이션](16/run.webp) | ![16 3단 쌍둥이 탑 · 종료](16/end.jpg) |

[원본 참조 · 16_zeroshot_8cube_twin_3towers_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/16_zeroshot_8cube_twin_3towers_60fps.mp4) · [재실행 로그](16/trial.json) · [WebP](16/run.webp)

## 17 · 3·2·2·1 계단

**완료 3/3 · 120초 이내 0/3** · 배치 39205 · 129.12 s

`큐브를 3·2·2·1 계단으로 쌓아 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![17 3·2·2·1 계단 · 시작](17/start.jpg) | ![17 3·2·2·1 계단 · 시뮬레이션](17/run.webp) | ![17 3·2·2·1 계단 · 종료](17/end.jpg) |

[원본 참조 · 17_zeroshot_8cube_staircase_3221_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/17_zeroshot_8cube_staircase_3221_60fps.mp4) · [재실행 로그](17/trial.json) · [WebP](17/run.webp)

## 18 · 8개 · 3열 패턴

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 89.12 s

`큐브 8개로 3열 패턴을 만들어 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![18 8개 · 3열 패턴 · 시작](18/start.jpg) | ![18 8개 · 3열 패턴 · 시뮬레이션](18/run.webp) | ![18 8개 · 3열 패턴 · 종료](18/end.jpg) |

[원본 참조 · 18_8cube_T2_rearrangement_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/18_8cube_T2_rearrangement_60fps.mp4) · [재실행 로그](18/trial.json) · [WebP](18/run.webp)

## 19 · 8개 · 엇갈림

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 88.52 s

`8개 큐브를 엇갈림 무늬로 배치해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![19 8개 · 엇갈림 · 시작](19/start.jpg) | ![19 8개 · 엇갈림 · 시뮬레이션](19/run.webp) | ![19 8개 · 엇갈림 · 종료](19/end.jpg) |

[원본 참조 · 19_8cube_T3_rearrangement_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/19_8cube_T3_rearrangement_60fps.mp4) · [재실행 로그](19/trial.json) · [WebP](19/run.webp)

## 20 · 16개 무작위 배치

**완료 3/3 · 120초 이내 0/3** · 배치 39205 · 205.08 s

`16개 무작위 배치를 정리해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![20 16개 무작위 배치 · 시작](20/start.jpg) | ![20 16개 무작위 배치 · 시뮬레이션](20/run.webp) | ![20 16개 무작위 배치 · 종료](20/end.jpg) |

[원본 참조 · 20_16cube_full_scramble_T2_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/20_16cube_full_scramble_T2_60fps.mp4) · [재실행 로그](20/trial.json) · [WebP](20/run.webp)

## 24 · 16개 전 위치 교환

**완료 3/3 · 120초 이내 0/3** · 배치 39205 · 204.28 s

`큐브 16개 전 위치를 교환해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![24 16개 전 위치 교환 · 시작](24/start.jpg) | ![24 16개 전 위치 교환 · 시뮬레이션](24/run.webp) | ![24 16개 전 위치 교환 · 종료](24/end.jpg) |

[원본 참조 · 24_honest_failure_16cube_T3_derangement_720p30.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/24_honest_failure_16cube_T3_derangement_720p30.mp4) · [재실행 로그](24/trial.json) · [WebP](24/run.webp)

## 27 · 벽돌 피라미드 3·2·1

**완료 3/3 · 120초 이내 0/3** · 배치 39205 · 149.08 s

`큐브로 3층 피라미드를 만들어 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![27 벽돌 피라미드 3·2·1 · 시작](27/start.jpg) | ![27 벽돌 피라미드 3·2·1 · 시뮬레이션](27/run.webp) | ![27 벽돌 피라미드 3·2·1 · 종료](27/end.jpg) |

[원본 참조 · 27_zeroshot_8cube_brick_pyramid_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/27_zeroshot_8cube_brick_pyramid_60fps.mp4) · [재실행 로그](27/trial.json) · [WebP](27/run.webp)

## 32 · 4개 · 좌우 간격

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 24.72 s

`큐브 4개의 좌우 간격을 조정해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![32 4개 · 좌우 간격 · 시작](32/start.jpg) | ![32 4개 · 좌우 간격 · 시뮬레이션](32/run.webp) | ![32 4개 · 좌우 간격 · 종료](32/end.jpg) |

[원본 참조 · 32_4cube_T1_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/32_4cube_T1_60fps.mp4) · [재실행 로그](32/trial.json) · [WebP](32/run.webp)

## 33 · 4개 · 안쪽으로

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 38.04 s

`큐브 4개를 안쪽으로 옮겨 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![33 4개 · 안쪽으로 · 시작](33/start.jpg) | ![33 4개 · 안쪽으로 · 시뮬레이션](33/run.webp) | ![33 4개 · 안쪽으로 · 종료](33/end.jpg) |

[원본 참조 · 33_4cube_T2_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/33_4cube_T2_60fps.mp4) · [재실행 로그](33/trial.json) · [WebP](33/run.webp)

## 34 · 4개 · 쌓인 큐브 분리

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 47.52 s

`쌓인 큐브 4개를 따로 놓아 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![34 4개 · 쌓인 큐브 분리 · 시작](34/start.jpg) | ![34 4개 · 쌓인 큐브 분리 · 시뮬레이션](34/run.webp) | ![34 4개 · 쌓인 큐브 분리 · 종료](34/end.jpg) |

[원본 참조 · 34_4cube_T3_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/34_4cube_T3_60fps.mp4) · [재실행 로그](34/trial.json) · [WebP](34/run.webp)

## 35 · 8개 · 빈칸 패턴

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 53.16 s

`8개 큐브로 빈칸 패턴을 만들어 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![35 8개 · 빈칸 패턴 · 시작](35/start.jpg) | ![35 8개 · 빈칸 패턴 · 시뮬레이션](35/run.webp) | ![35 8개 · 빈칸 패턴 · 종료](35/end.jpg) |

[원본 참조 · 35_8cube_T1_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/35_8cube_T1_60fps.mp4) · [재실행 로그](35/trial.json) · [WebP](35/run.webp)

## 36 · 4×6 퍼즐 · 혼합색

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 15.40 s

`4×6 혼합색 퍼즐을 맞춰 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![36 4×6 퍼즐 · 혼합색 · 시작](36/start.jpg) | ![36 4×6 퍼즐 · 혼합색 · 시뮬레이션](36/run.webp) | ![36 4×6 퍼즐 · 혼합색 · 종료](36/end.jpg) |

[원본 참조 · 36_puzzle4x6_T1_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/36_puzzle4x6_T1_60fps.mp4) · [재실행 로그](36/trial.json) · [WebP](36/run.webp)

## 37 · 4×6 퍼즐 · 전체 반전

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 18.04 s

`4×6 퍼즐의 색을 전체 반전해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![37 4×6 퍼즐 · 전체 반전 · 시작](37/start.jpg) | ![37 4×6 퍼즐 · 전체 반전 · 시뮬레이션](37/run.webp) | ![37 4×6 퍼즐 · 전체 반전 · 종료](37/end.jpg) |

[원본 참조 · 37_puzzle4x6_T2_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/37_puzzle4x6_T2_60fps.mp4) · [재실행 로그](37/trial.json) · [WebP](37/run.webp)

## 38 · 4×6 퍼즐 · 대각선

**완료 3/3 · 120초 이내 3/3** · 배치 39205 · 19.16 s

`4×6 퍼즐을 대각선 형태로 맞춰 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![38 4×6 퍼즐 · 대각선 · 시작](38/start.jpg) | ![38 4×6 퍼즐 · 대각선 · 시뮬레이션](38/run.webp) | ![38 4×6 퍼즐 · 대각선 · 종료](38/end.jpg) |

[원본 참조 · 38_puzzle4x6_T3_60fps.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/38_puzzle4x6_T3_60fps.mp4) · [재실행 로그](38/trial.json) · [WebP](38/run.webp)

## 41 · 자유 누르기

**자유 탐색 · 미채점** · 배치 39205 · 31.00 s

`버튼 자유 누르기를 실행해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![41 자유 누르기 · 시작](41/start.jpg) | ![41 자유 누르기 · 시뮬레이션](41/run.webp) | ![41 자유 누르기 · 종료](41/end.jpg) |

[원본 참조 · 41_random_play_puzzle4x6_15s.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/41_random_play_puzzle4x6_15s.mp4) · [재실행 로그](41/trial.json) · [WebP](41/run.webp)

## W0 · 경로 후보 비교

**자유 탐색 · 미채점** · 배치 39205 · 111.36 s

`경로 후보를 서로 비교해 줘`

| 시작 | 시뮬레이션 | 종료 |
|:---:|:---:|:---:|
| ![W0 경로 후보 비교 · 시작](W0/start.jpg) | ![W0 경로 후보 비교 · 시뮬레이션](W0/run.webp) | ![W0 경로 후보 비교 · 종료](W0/end.jpg) |

[원본 참조 · W0_planning_trails.mp4](https://huggingface.co/datasets/sel0000/Multiple-Loops/blob/119b15f490e5bb0f20b9fadcb4cff1b32e2bb61f/task/W0_planning_trails.mp4) · [재실행 로그](W0/trial.json) · [WebP](W0/run.webp)
