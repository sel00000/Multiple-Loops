# 두산 A0912 위성 조립 시연

## 독립 실행본

Windows에서 [A0912-autonomous.cmd](A0912-autonomous.cmd)를 연다. AprilTag와 물체 고정 보조를 사용하지 않는 단팔·양팔 시뮬레이션이다. [실행 안내](AUTONOMY.md) · [영상과 과제별 결과](results/autonomy/index.html) · [PDF](results/autonomy/A0912-autonomy.pdf)

```bash
bash scripts/offline_autonomy.sh -m scripts.assemble '작업대의 부품 세 개를 모두 조립해 줘' --world examples/autonomy/power.json
```

최소 설치본은 조작 36/36, 거부 12/12를 확인했다. 사용자 영상에 대응하는 채점 과제 24종은 세 배치에서 72/72를 완료했다. 120초 이내에는 51/72였다. DexBench v1 공간 조건을 A0912로 변환한 240회는 공식 점수와 구분한다. [변환 방식](Benchmark/autodex/README.md)을 참고한다.

## 이전 태그·PocketDP3 실험

[**시연 영상과 평가 대시보드**](results/campaign/index.html) · [3쪽 결과 보고서](results/campaign/A0912-report.pdf) · [모델·학습·실패 분석과 실물 이행](CAMPAIGN.md) · [수식과 설계](architecture/learning_math.md) · [AprilTag 인쇄용 A4](results/campaign/apriltag_A4.pdf)

이 문서는 MuJoCo 4.1.0 지상 조립 실험용이다. 모델과 평가 파일은 이 작업 폴더에 있다. **실제 로봇에 명령을 보내지 않는다.** 예전 양팔 배포본과 논문 그림은 [기존 README](README_4.0.1.md)와 [기존 보고서](REPORT.md)에 보존했다. 이전 시험의 50회 결과는 아래 10회 시험과 다른 기록이다.

| [고정 테이블 · 태양광 패널 장착](results/campaign/table_tagged.mp4) | [V자 프레임 · 두 부품 동시 삽입](results/campaign/pair_tagged.mp4) |
|---|---|
| [![단팔](results/campaign/table_tagged.png)](results/campaign/table_tagged.mp4) | [![양팔](results/campaign/pair_tagged.png)](results/campaign/pair_tagged.mp4) |
| 8.90초, 10 Hz, PocketDP3 + 시연 궤적 보정 | 17.96초, 25 Hz, 양팔 행동복제 |

## GitHub에서 이전 실험 복원하기

[설치 안내](README.md#installation)에 따라 저장소를 복제한 뒤 루트에서 실행합니다. 로그인은 필요 없습니다. `legacy`는 시연 가중치와 [PocketDP3·OpenDM의 버전별 파일](release/vla.json)을 복원합니다. 전체 학습 데이터와 `task` 영상도 필요하면 `legacy` 대신 `all`을 사용합니다.

```bash
uv venv --python 3.11 .venv-train
uv pip install --python .venv-train/bin/python -r scripts/requirements-dm05.txt
export ASSEMBLY_PYTHON="$PWD/.venv-train/bin/python"
"$ASSEMBLY_PYTHON" scripts/fetch_multiple_loops.py legacy
"$ASSEMBLY_PYTHON" scripts/fetch_multiple_loops.py --check legacy
bash scripts/demo.sh both --headless
```

새로 받은 소스는 저장소 옆의 `../VLA`에 둡니다. 기존 파일의 해시가 다르면 덮어쓰지 않고 중단합니다. OpenDM을 사용한 한국어 지시 검사에는 아래의 별도 DM0.5 가중치가 필요합니다. [논문과 코드 출처](README.md#출처) · [전문가 시연과 검증 기록](results/campaign/records)

## 이 PC에서 바로 시연하기

Windows에서 **`A0912-demo.cmd`**를 실행한다. WSL의 Ubuntu와 WSLg, 설치해 둔 `~/.venvs/assembly-campaign41`을 사용한다. 아래 두 명령은 각각 창을 띄우는 시연과 창 없는 순차 검증이다. 시연에는 사전에 지정한 작업과 학습된 가중치를 사용한다. 한국어 인식은 다음 절에서 별도로 실행한다.

```bash
cd '/mnt/c/조립task/Assembly-AI-VLA-main'
source ~/.venvs/assembly-campaign41/bin/activate
bash scripts/demo.sh both
bash scripts/demo.sh both --headless
```

`both`를 `table` 또는 `pair`로 바꾸면 하나씩 실행된다. 스크립트는 이 폴더의 `.venv`가 있으면 우선 사용한다. `ASSEMBLY_PYTHON`으로 Python 경로를 지정할 수 있다. 직접 제어할 때는 아래처럼 실행한다. 창이 필요하면 단팔의 `--headless`를 빼고 양팔에는 `--wide`를 붙여 `MUJOCO_GL=glfw`로 실행한다.

```bash
export MUJOCO_GL=egl ASSEMBLY_DEVICE=cpu OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
python -m assembly.lab language --root runs/table --task panel_mount --fixed-task \
  --policy guided --apriltag --split test --index 0 --headless
python -m assembly.fit_eval --checkpoint results/campaign/pair.npz \
  --coupler-margin .0005 --apriltag --seed 62000
```

두 명령의 `--apriltag`는 56 mm tag36h11과 깊이 영상을 결합해 시작 위치를 얻는다. 이를 빼면 기존 표식을 사용한다. 자동 경로는 태그 누락, 불일치, 두 정책의 큰 위치 예측 차이 등으로 보류할 수 있다. 실행 기록은 단팔 `runs/table/sessions/`, 양팔 표준 출력에 남는다.

## 한국어 지시

OpenDM DM0.5는 BF16 지원 CUDA GPU와 모델 캐시를 사용한다. 이 PC에서 설치와 추론을 확인했다. `ASSEMBLY_DEVICE=cpu`는 동작 정책 평가 설정이다. DM0.5는 별도로 CUDA를 사용한다. 고정 작업 모드와 달리 아래 명령은 실제로 이미지와 한국어를 모델에 전달한다.

```bash
python -m assembly.lab language --root runs/table --task panel_mount --policy guided \
  --prompt 'A에 있는 태양광 패널을 들어 B의 틀에 달아 줄래' \
  --apriltag --split test --index 20 --headless
```

`--task`는 시뮬레이션에 설치한 부품을 지정한다. 분류기에 답을 주지 않는다. 다른 부품, 역방향, 부정·모호한 요청은 거부할 수 있고 이때 `language`는 실패 종료 코드를 반환한다. 사람이 대기하며 인계하려면 `operate`를 사용한다. [명령별 결과](results/campaign/commands.csv)에는 기본 문장, 학습에 없는 표현, 보류 조건을 구분했다.

| 실험 | 성공 | 범위 |
|---|---:|---|
| 단팔 IK 전문가 | 60/60 | 정답 위치 이용 |
| PocketDP3 단독 | 22/60 | 첫 RGB-D 색상 표식, 작업 6종 |
| 검증으로 기술 선택 | 49/60 | 작업당 검증 배치 3개로 고정 |
| PocketDP3 + 학습된 궤적 보정 | 58/60 | 색상 표식, 작업 지정 |
| 같은 보정 정책 + AprilTag | 57/60 | 작업 지정, 태그와 깊이 융합 |
| 한국어 지시부터 조립 완료 | 30/36 → 32/36 | 색상 표식 → 태그, 두 조건 모두 올바른 보류 18/18 |
| V자 양팔 동시 삽입 | 10/10 | RGB 행동복제와 태그 조건 각각 10회 |
| 실시간 학습 후 고정 평가 | 6/10 | 사각 핀, 스크립트 개입, 무작위 초기화 |
| 소형 ACT | 10/10 | 전문가 시연으로 학습한 픽앤플레이스 |

작업 수가 적고 초기 배치를 조건 간에 공유한다. 전체 결과는 [시행별 CSV](results/campaign/trials.csv), [거리 오차 CSV](results/campaign/tag_errors.csv), [95% Wilson 구간](results/campaign/summary.json)에서 확인할 수 있다.

## 압축본 옮기기

`exports/A0912-demo.zip`은 이 프로젝트와 같은 높이에 `VLA/`를 만든다. 학습된 동작 정책, 단팔·양팔 모델, 실행 코드와 보고서를 포함한다. 녹화 영상을 보려면 압축을 풀고 `Assembly-AI-VLA-main/results/campaign/index.html`을 연다. 두 시연을 다시 돌리려면 아래의 Python 환경이 필요하다.

`exports/A0912-data.zip`은 동일한 상위 폴더에 풀어 합친다. LeRobot 데이터 두 세트, 이전 양팔 실행 기록, 보고서의 실시간 학습 기록, `task/` 영상 26개가 들어 있다. 데이터 검증·재학습·전체 테스트는 두 압축본을 함께 푼 상태에서 실행한다. 외부의 DM0.5 대형 가중치, Python 가상환경과 논문 PDF는 포함하지 않았다. 압축본에 붙은 `.sha256` 파일로 해시를 검사할 수 있다. 이 PC에서는 `python scripts/pack_campaign.py`로 다시 만든다.

## 새 PC의 환경

Ubuntu 또는 WSL의 Python 3.11, EGL·GLFW를 지원하는 OpenGL, 학습 및 언어 추론용 NVIDIA GPU를 기준으로 한다. 데이터 작성·검증은 PyTorch 의존성을 분리한 Python 3.12를 쓴다. `uv`가 준비되어 있다면 작업 폴더에서 다음과 같이 설치한다. 현재 PC에는 두 환경이 이미 있다.

```bash
uv venv --python 3.11 ~/.venvs/assembly-campaign41
uv pip install --python ~/.venvs/assembly-campaign41/bin/python -r scripts/requirements-dm05.txt
uv venv --python 3.12 ~/.venvs/sat-lerobot
uv pip install --python ~/.venvs/sat-lerobot/bin/python -r scripts/requirements-lerobot.txt
source ~/.venvs/assembly-campaign41/bin/activate
export LEROBOT_PYTHON="$HOME/.venvs/sat-lerobot/bin/python"
export MUJOCO_GL=egl ASSEMBLY_DEVICE=cpu OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
```

- 같은 상위 폴더의 `VLA/Diffusion_Policy-PocketDP3-main/PocketDP3/Pocket-3D-Diffusion-Policy`와 `VLA/VLA-opendm-main` 소스를 사용한다. `task/`의 영상은 카탈로그 확인에 쓴다.
- 새 PC에서 한국어 모델까지 쓰려면 `python -m assembly.dm05`로 [Dexmal/DM05](https://huggingface.co/Dexmal/DM05) 고정 리비전을 한 번 받아야 한다. 이때만 모델을 내려받는다. 기본 두 시연은 DM0.5 파일 없이 동작한다.
- 시뮬레이션용 환경에 `requirements.txt`를 추가 설치하면 이전 배포본 의존성과 충돌할 수 있다. `scripts/requirements-dm05.txt`를 단독 사용한다. LeRobot 전용 환경의 MuJoCo 4.0.1은 데이터 도구용이다.
- 동영상 재생성에는 `ffmpeg`의 libx264와 맑은 고딕 `malgun.ttf`, `malgunbd.ttf`가 필요하다. `CUBE_FONTS`로 글꼴 폴더를 바꿀 수 있다. 태그 PDF 재생성은 PyMuPDF가 있는 환경에서 `python scripts/tag_sheet.py`를 실행한다.

## 모델과 데이터 검증

```bash
python -m assembly.robot_model
python -m assembly.check_robot --trials 2 --out runs/verify/model.json
python -m assembly.lab lerobot --root runs/table --verify
python -m assembly.fit_lerobot verify runs/fit/lerobot
python -m pytest -q
```

검증한 전문가 데이터는 [단팔 48편](results/campaign/lerobot.json)과 [양팔 96편](results/campaign/lerobot_pair.json)입니다. `python scripts/fetch_multiple_loops.py all`로 복원하고 `python scripts/fetch_multiple_loops.py --check all`로 내려받은 파일을 검사합니다.

## 처음부터 전문가 시연 생성과 학습

`runs/new_table`과 `runs/new_pair`는 새 폴더로 시작한다. 같은 인덱스의 원본 시연이 있으면 덮어쓰기를 거부한다. 아래 첫 줄에서 새 루트를 정한다. 정책을 저장하는 이름은 모두 해당 루트 기준이다.

```bash
R=runs/new_table
python -m assembly.lab collect --root "$R" --task all --trials 8
python -m assembly.grounded --root "$R"
for t in pick_place peg_in_hole part_fit panel_mount satellite_join module_dock; do
  ASSEMBLY_DEVICE=cuda python -m assembly.lab train --root "$R" --task "$t" \
    --policy pocket --updates 3000 --batch 32 --seed 7
done
ASSEMBLY_DEVICE=cuda python -m assembly.lab train --root "$R" --task pick_place \
  --policy act --updates 3000 --batch 32 --seed 7
python -m assembly.dm05_intent --root "$R"
python -m assembly.experience both --root "$R" --validation 3 --trials 10 \
  --task all --output "$R/results"
python -m assembly.fit_collect --regenerate runs/new_pair --episodes 96 --jobs 4
python -m assembly.campaign_dual pair --dataset runs/new_pair/lerobot \
  --jobs 4 --trials 10 --output runs/new_pair/results
```

`collect`는 로컬 원시 기록에서 LeRobot v3를 만들고 검증한다. `--raw-only`를 사용했으면 나중에 `python -m assembly.lab lerobot --root "$R"`를 실행한다. 학습 경로는 LeRobot을 우선 사용하며 채점용 `truth.npy`를 읽지 않는다. 새로 만든 양팔 데이터에는 엔진 버전에 따른 미세한 차이가 있을 수 있다. 기존 시험과 정확히 같은 비교를 하려면 기존 데이터와 체크포인트를 사용한다.

## 무작위 초기화부터 실시간 학습

```bash
python -m assembly.lab live --root runs/table --operator scripted --task peg_in_hole \
  --episodes 10 --autonorm 2 --demos 6 --takeover-at 25 --headless
python -m assembly.lab eval --root runs/table --policy live --task peg_in_hole \
  --checkpoint runs/table/live/peg_in_hole-1797278428215536226 --split test --trials 10
```

둘째 명령은 보고서에 대응하는 고정 세션을 평가한다. 방금 수집한 세션을 평가하려면 출력된 새 세션 경로를 지정한다. `--fast`는 학습 스레드에 주어지는 시간을 바꾸므로 시간 비교 실험에서 제외한다. 같은 시드를 사용해도 업데이트 수와 공개 시점은 달라질 수 있다.

## 사람의 개입과 ACT

```bash
MUJOCO_GL=glfw python -m assembly.lab live --root runs/table --operator umi \
  --task peg_in_hole --autonorm 2 --episodes 10 --calibration examples/umi_calibration.json
# 두 번째 터미널에서 같은 Python 환경으로 실행
python -m assembly.live_keys
```

키보드 대역 조작은 Space를 누른 채 W/S, A/D, R/F로 X·Y·Z 이동, E/Q로 닫기·열기, Shift로 미세 조작한다. Space를 놓으면 유지한다. 실시간 학습에서 Enter는 자율 재개, X는 대기, Y/N은 성공·실패 라벨, Esc는 종료다. 성공 라벨만으로 물리 채점 실패를 바꿀 수 없다. 실제 UMI는 [통신 형식과 보정](CAMPAIGN.md#umi)을 참고한다.

```bash
# 말로 표현하기 어려운 시연은 수동 수집
MUJOCO_GL=glfw python -m assembly.lab operate --root runs/table --task pick_place \
  --policy manual --calibration examples/umi_calibration.json
# 성공한 순수 수동 데이터가 수집된 뒤에만 실행
ASSEMBLY_DEVICE=cuda python -m assembly.lab train --root runs/table --task pick_place \
  --policy act --source human --updates 3000
python -m assembly.lab eval --root runs/table --task pick_place --policy act \
  --checkpoint runs/table/checkpoints/act_pick_place_human.pt --split test --trials 10
# OpenDM이 거부하거나 동작 중 사람이 개입하면 UMI로 인계
MUJOCO_GL=glfw python -m assembly.lab operate --root runs/table --task panel_mount \
  --policy guided --apriltag --prompt 'A에서 B로 적당히 해 줄래' \
  --calibration examples/umi_calibration.json
```

`operate`는 현재 에피소드에서 인계 후 자동으로 복귀하지 않는다. ACT 자율 실행은 `--policy act`와 학습한 체크포인트로 명시한다. 사람 조작과 키보드 테스트는 서로 다른 `--root`로 분리하는 것이 좋다.

## 고정 체크포인트 평가와 task 영상 과제

아래 시험은 새 출력 경로에 저장하므로 보고서 원본을 유지한다. 6개 단팔 작업별 시험은 `--policy validated`로 검증에서 고른 기술만 다시 실행할 수도 있다.

```bash
D=runs/verify
python -m assembly.experience test --root runs/table --task all --trials 10 --output "$D"
python -m assembly.campaign_dual pair --jobs 4 --trials 10 --output "$D"
python -m assembly.tag_eval --root runs/table --jobs 3 --trials 10 --out "$D"
python -m assembly.dm05_eval --root runs/table --policy guided --layouts 3 --start 20 --out "$D/language.json"
python -m assembly.dm05_eval --root runs/table --policy guided --layouts 3 --start 20 --apriltag --out "$D/language_tags.json"
python -m assembly.lab eval --root runs/table --task pick_place --policy act --split test --trials 10
python -m assembly.lab eval --root runs/table --task panel_mount --policy opendm --split test --start 20 --trials 1
python -m assembly.campaign_dual video --task-folder ../task --jobs 4 --output "$D"
MUJOCO_GL=glfw python -m assembly.vision_task 08 --scenario both --seed 8801 --view
```

`task` 영상 26개 중 목표를 채점하는 24개는 기준 조건 24/24, 변경 조건 24/24다. 자유 누르기 `41`과 경로 비교 `W0`은 시연 전용이다. 영상별 변환은 [매핑과 시행 기록](results/campaign/video.json)을 참고한다.

## 영상과 집계 재생성

```bash
python -m assembly.showcase table --apriltag
python -m assembly.showcase pair --apriltag
python -m assembly.campaign_report
```

이 명령은 `results/campaign`에 시연과 집계를 다시 쓴다. `campaign_report`는 이 폴더의 전체 실험 JSON을 읽어 HTML과 CSV를 만든다. 대표 시행의 분석 문구는 이 보고서에 맞춰 작성했다. 실험 조건을 바꿨다면 문구도 점검한다. HTML은 로컬 브라우저로 열고 A4로 인쇄할 수 있다. 이전 배포본을 검증하려면 `python scripts/rebuild_submission.py`를 사용한다. `submission/A0912-Assembly.zip`은 과거 배포본 전용이다.
