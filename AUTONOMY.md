# A0912 독립 실행과 검증

[실행 결과와 영상](results/autonomy/index.html) · [2쪽 PDF](results/autonomy/A0912-autonomy.pdf) · [39초 MP4](results/autonomy/A0912-autonomous.mp4) · [설계](architecture/autonomy-spec.md) · [DexBench 변환 명세](Benchmark/autodex/README.md)

**확인한 범위**　A0912와 2F-85의 MuJoCo 4.1.0 지상 시뮬레이션에서 한국어 지시를 받고 동작을 끝냈다. Astra, 외부 API, 원격 조작, AprilTag, ArUco, 위치를 알려 주는 색상 띠, 물체를 손에 묶는 제약을 모두 제외한 실행 경로는 `scripts.assemble`이다. 실물 로봇을 구동하지 않는다.

## 바로 실행

이 PC의 Windows에서는 `A0912-autonomous.cmd`를 연다. 고정 테이블 3단계와 V자 양팔 동시 삽입이 순서대로 열린다. WSL Ubuntu와 WSLg가 필요하다. 종료 버튼을 누르면 실행을 중단한다. 기존 `A0912-demo.cmd`는 이전 태그 실험이다.

WSL에서 창 없이 네트워크 차단까지 강제하려면 아래처럼 실행한다. 명령별로 별도 프로세스가 시작된다. 작업 이름, 체크포인트 이름이나 정답 좌표를 전달할 필요가 없다.

```bash
# Multiple Loops 저장소 루트에서 실행
bash scripts/autonomous_demo.sh --headless
bash scripts/offline_autonomy.sh -m scripts.assemble '작업대의 부품 세 개를 모두 조립해 줘' --world examples/autonomy/sensors.json --index 913
bash scripts/offline_autonomy.sh -m scripts.assemble '위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘' --index 0
bash scripts/offline_autonomy.sh -m scripts.assemble '양팔로 두 블록을 동시에 소켓에 끼워 줘' --index 62000
bash scripts/offline_autonomy.sh -m scripts.assemble '외력으로 흐트러진 블록을 다시 배치해 줘' --index 39205
bash scripts/offline_autonomy.sh -m scripts.assemble '네 큐브를 교차로 재배치해 줘' --reference results/autonomy/novel/reference_2.npz --index 6192
```

- `--world`는 물리 작업대에 놓을 부품 목록이다. 생략하면 직접 순서를 말한 지시는 시연용 부품 세트를 고르고, 개수만 말한 지시는 기본 전원부 세트를 쓴다. 고정된 다른 세트에서 부품이 보이지 않거나 숫자가 틀리면 멈춘다. `--index`는 환경 배치 번호다. 평가 때는 실행기 밖에서 배치를 고정했다.
- `--out 새파일.json`은 관측·행동·채점을 보관한다. 성공은 `true`, 거부와 실패는 `false`, 자유 탐색은 `null`이다. 명령 전체가 불명확하면 행동 전에 거부한다. 양팔, 단팔, 블록 배치를 한 문장에 섞지 않는다.
- GUI에서는 위 명령의 `bash scripts/offline_autonomy.sh` 자리에 `MUJOCO_GL=glfw ~/.venvs/assembly-campaign41/bin/python`을 쓰고 끝에 `--view --speed 1.5`를 붙인다. 창을 띄울 때는 화면 서버가 필요하므로 소켓 차단을 적용하지 않는다.
- `--reference`는 보정된 다중 시점 RGB-D NPZ이다. 물체 집합이 맞아야 한다. `--dm05`는 원래 단팔 여섯 기술에 추가 승인을 요구한다. 별도 로컬 DM0.5 캐시와 GPU를 갖춘 개발 환경에서만 쓴다.

## 독립성 시험

[최종 기록](results/autonomy/independent.json)에는 사용한 파일과 Python 패키지, 50개 응답 전부를 남겼다. [실행기](scripts/independent.py)가 임시 작업 폴더에 로봇 형상, 코드, 통합 NPZ 한 벌과 메타데이터만 복사한다. 자식 프로세스에는 지시문과 배치 번호만 준다. 정답 표, 영상 26개, 훈련 데이터, 이전 결과, 추가 정책, 태그 모듈은 복사하지 않는다. 시뮬레이터와 정책은 같은 프로세스에 있고 판정기는 종료 후에 응답을 비교한다. 알려진 부품 규격·작업 문법·과제 템플릿은 프로그램에 들어 있다.

[격리 실행기](scripts/offline_autonomy.sh)는 홈 폴더와 환경 변수를 초기화하고 표준 입력을 닫는다. Linux seccomp로 새 소켓 생성, 연결, io_uring 활성화를 거부한다. 설정은 하위 프로세스로 이어진다. 태그와 외부 언어 모델 모듈을 차단하며 PyTorch, Transformers, LeRobot도 없는 Python 환경을 따로 썼다. 호스트 파일 시스템 전체를 격리하는 보안 샌드박스는 아니다. 관찰용 콜백은 제어 주기마다 물체 고정 제약을 점검한다. 큐브 과제는 모델 컴파일 때 파지용 weld 자체를 제거한다.

| 시험 | 결과 | 범위 |
|---|---:|---|
| 별도 설치에서 조작 지시 | 36/36 | 동결한 49문장 중 채점 35개와 부품 수만 말한 지시 1개 |
| 잘못된 지시 | 12/12 거부 | 취소, 반대 방향, 충돌하는 순서 등. 명령 0회 |
| 탐색 | 2회 | 41과 W0. 성공률에서 제외 |
| 단팔 7종 | 70/70 | 일반 6종과 적응한 센서 각 10배치. 다른 부품이 함께 있는 작업대 |
| 복합 지시 | 20/20 | 4가지 순서, 각 5배치. 한 물리 장면을 유지 |
| V자 양팔 | 10/10 | 67400~67409. 두 블록을 동시에 잡아 삽입 |
| 세 부품 자동 순서 | 35/35 | 7종 중 3종, 모든 조합을 한 배치씩 |
| 외부 목표 그림 | 3/3 | 4개 큐브의 새 위치와 두 쌍의 적층, 설계 좌표로 재채점 |
| 비대칭 센서 | 0/10 → 10/10 | 같은 보류 배치에서 적응 전후의 전체 실행을 비교 |

[기본 시험](results/autonomy/suite/report.json) · [지시문 목록](Benchmark/challenge.json) · [순서 계획](results/autonomy/novel/report.json) · [새 목표 재채점](results/autonomy/novel/unassisted.json) · [실패 학습](results/autonomy/adapt.json). 표의 실험은 일부 시나리오가 겹치므로 성공률을 합산하지 않는다. `mission.held_out()`은 개발 중 오류 분석에 사용했다. 독립 지시는 모델 출력을 보기 전에 별도 파일로 고정했으며 알려진 문법 안에서 작성했다.

## task 폴더와 마찰 파지

[원본 26개](https://huggingface.co/datasets/sel0000/Multiple-Loops/tree/main/task)는 동영상이다. [과제 정의](assembly/transfer_cases.py)에 부품 색상·층·목표 관계를 수동으로 옮겼다. 각 영상의 SHA-256과 이름은 [기록](results/autonomy/suite/report.json)의 `clips`에 있다. 원본 영상과 같은 초기 상태나 카메라 궤적을 정밀 복원했다는 의미는 없다. 목표는 별도로 렌더링한 RGB-D 또는 사용자가 준 참조 프레임으로 제시한다. 번호별 장면을 선택하고 부품 중심과 장애물은 실제 렌더링한 관측에서 찾는다.

1. 이전 `assembly.autonomous`의 큐브 제어기는 양쪽 손가락 압력을 확인한 뒤 임시 고정을 사용했다. [보조만 제거한 대조군](results/autonomy/constraints.json)에서 20개 큐브 과제 모두 들기 실패, 버튼만 4/4였다. 이전 수치 24/24 및 120초 이내 22/24는 이 보조 경로의 결과다.
2. [새 제어기](scripts/friction.py)는 보이는 여유 공간을 기준으로 손목을 돌리고, 잡는 높이·개구 폭과 임시 적치 위치를 정한다. 매 이송 뒤 장면을 다시 읽고 지지 관계와 장애물을 계산한다. 80mm 큐브를 85mm 그리퍼로 집는다. 운반 중 2ms 물리 갱신마다 양쪽 패드에 양의 접촉력이 유지돼야 한다. 충돌과 압력 상실을 실패로 기록한다.
3. [마찰 파지 결과](results/autonomy/friction.json)는 0, 8167, 39205에서 각각 24/24, 총 72/72다. 0은 기준 배치이고 8167은 개발에 활용했다. 추가 배치 39205에서 24/24였다. 변형은 더미별 XY ±2mm 이동, 버튼 초기 상태 변경이다. 120초 이내에는 51/72였다. 03·12·16·17·20·24·27번은 재파지, 대기, 여러 번의 이송으로 초과했다. 시뮬레이션 시간과 연산에 걸린 시간은 다르다.
4. 08번은 장착 후 **높이 10mm에서 옆으로 밀어** 약 155mm 떨어진 큐브를 관측하고 다시 넣었다. 위와 아래의 깊이가 다른 홈은 같은 재질로 렌더링했고 충돌체는 상자다. 통로 차단과 뒤집힘까지 동시에 시험한 기존 경로에는 고정 보조가 있다. 그 난도의 무보조 복구는 검증하지 않았다.

## DexBench를 적용한 범위

[원본 프로토콜](Benchmark/DexBench-main/docs/Eval_Protocol.md)은 RBY1과 Wuji 손 두 개의 62개 관절을 사용한다. [원본 실행 안내](Benchmark/DexBench-main/docs/Getting_Started.md)의 Isaac Sim 환경도 다르다. 이번 PC는 RTX 4060 8GB이며 시험용 Python에 Isaac Sim과 Isaac Lab이 없다. **아래 수치는 A0912 로컬 공간 변동 시험 전용이다. 공식 DexBench 점수나 리더보드 성능이 아니다.**

| 원본 조건 | A0912 시험 | train | GA-S | 최종 XY 평균 / 최대 |
|---|---|---:|---:|---:|
| m1 세제 서랍 | 사각 핀 삽입 | 60/60 | 60/60 | 0.436 / 0.861mm |
| m2 S2 커넥터 | 직사각 커넥터 삽입 | 60/60 | 60/60 | 0.487 / 0.925mm |

원본 v1 동결 행과 채점기를 사용했다. 두 조건의 train은 평가 범위 이름이며 모델 갱신에 쓰지 않았다. 베이스 위치·회전과 물체 이동량을 고정 작업대 좌표로 환산했다. 원래 물체 회전, 질량, 시간 제한은 재현하지 않았다. 물체의 종류, 관절, 제어 주기와 성공 조건도 달라졌다. 각 셀의 원본 채점기 95% 베타 사후 구간은 약 94.13~99.96%다. 240행을 별도 프로세스에서 재실행해 로그 전체가 일치했다. [변환과 출처](Benchmark/autodex/README.md) · [점수](results/autonomy/dex/report.json) · [시행별 기록](results/autonomy/dex/episodes.jsonl)


## 모델과 성공 판정

- **통합 정책**　`runs/autonomy/unified.npz`와 `unified.json`을 로드한다. 상위 모델은 문자 1~4그램의 가중 회귀로 문장별 행동을 제안하고 관측한 영역과 작업 완료 여부를 결합해 진행·접근·보류를 선택한다. 문법은 지시 전체와 순서, 부정, 중복, 방향을 검사한다. 하위 모델은 별도 신경망이 추론한 부품 분포를 RGB-D의 높이·윤곽에 대응시킨다. 두 선택이 다르면 거부한다. 시각 전처리와 계획에서 기하 계산과 규칙을 사용한다.
- **모션 학습**　리로봇(LeRobot v3) 전문가 시연 단팔 48개에서 89시점 TCP·그리퍼 궤적의 공통 선형 기저를 학습했다. 시작점과 목표점, 높이를 관측으로 대입하고 IK로 관절 명령을 생성한다. 단팔 제어는 10Hz, 물리는 2kHz다. 양팔 96개는 첫 RGB와 관절 상태로부터 팔별 다항 회귀로 449개 명령을 만든다. 25Hz, 물리 500Hz, 연결 관절 여유 0.0005rad를 사용한다. 동시 삽입 동작은 첫 관측 이후 열린 루프로 실행한다. 블록 계획에는 기존 양팔 행동복제 모델의 단계별 시간 곡선을 가중치에 포함했다. 훈련 출처와 해시는 메타데이터에 있다.
- **OpenDM과 PocketDP3**　별도의 [오프라인 OpenDM 실행](results/autonomy/dm05-triplet.json)에서 Dexmal/DM05의 고정된 시각·언어 특징과 학습한 의도 분류기가 원문 세 절을 승인하고 조립이 끝났다. GPU 실행 명령은 아래에 있다. 기본 독립 시험에는 대형 VLA와 PocketDP3를 로드하지 않는다. 이전 PocketDP3, ACT와 UMI 실험은 [기존 실험 기록](CAMPAIGN.md)에 있다. 여러 대형 VLA를 하나의 신경망으로 합쳤다는 의미는 없다.
- **순서와 적응**　부품 수만 주면 알려진 부품 중 현재 보이는 대상을 찾고, 선행 관계를 만족하는 후보들 중 누적 이동 거리가 짧은 순서를 고른다. 완료 후 남은 대상을 다시 계획한다. 센서는 이름과 규격을 미리 알지만 운동 시연에는 없었다. 손잡이와 하우징의 관측 차이를 이용해 0, −1, −0.5, 0.5, 1, 1.5의 보정 계수를 4배치씩 시도했다. 유일하게 4/4인 1을 선택했고 분리된 검증 4배치에서 0/4에서 4/4로 개선했다. 새 파일로만 승격한다. 시험 중에는 학습하지 않는다.
- **성공 조건**　단팔은 양면 접촉, 45mm 이상 상승, 정렬, 목표 접촉, 과제별 XY·각도 허용차, 높이 오차 1.5mm 미만, 개방·후퇴 후 3회 연속 안정을 확인한다. 앞서 놓은 부품은 다음 작업 중 매 주기 허용차를 지켜야 한다. 양팔은 동시 60mm 이상 상승, 각각 XY 오차 1.5mm 이하, 회전 1° 이하, 17.5mm 이상 삽입과 해제·지지·정지를 26개 표본으로 검사한다. 큐브는 8mm 이내, 기울기 5° 이내, 지지 접촉과 정지 상태가 26회 이어져야 한다.
- **한계**　보정된 카메라, 알려진 작업대 높이와 색·형상, 제한된 한국어 문법을 전제로 한다. 단팔은 서로 다른 부품 3종까지 각각 독립된 지그에 놓는다. 실제 위성 한 대에 체결하거나 전기 접촉을 확인하지 않았다. 가려지거나 기울어진 부품은 보류할 수 있다. 파지를 놓치고 부품이 시작 쪽에 남으면 한 번 재관측 후 재시도한다. 미등록 부품과 임의 작업의 무시연 학습, 몇 분 내 학습 보장, 실기 성능은 검증하지 않았다. 실기 이전에는 카메라 외부 보정, 가림·조명·마찰·지연 변화와 제어 주기 차이를 다시 평가해야 한다.

## 재현 절차

GitHub에서 받은 경우 [다운로드 안내](README.md)에 따라 가중치와 원본 영상을 복원한다. 이전에 만든 로컬 A0912-autonomy.zip을 사용할 경우 새 폴더에 풀고 `Assembly-AI-VLA-main` 안에서 실행한다. 원본 영상은 이 폴더와 같은 높이에 `task`로 둔다. 명령은 Linux x86-64 또는 WSL Ubuntu, Python 3.11, EGL과 libseccomp.so.2를 사용한다. 처음 환경을 설치할 때만 패키지 저장소 또는 로컬 캐시가 필요하다. 아래 결과 경로는 새 경로여야 한다.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r scripts/requirements-autonomy.txt
export ASSEMBLY_PYTHON="$PWD/.venv/bin/python"
bash scripts/autonomous_demo.sh --headless
bash scripts/offline_autonomy.sh -m Benchmark.autodex --verify
bash scripts/offline_autonomy.sh -m Benchmark.autodex --replay --jobs 4
bash scripts/offline_autonomy.sh -m assembly.autonomy_eval --verify
.venv/bin/python -m scripts.independent --python "$ASSEMBLY_PYTHON" --jobs 4 --out rerun/independent.json
bash scripts/offline_autonomy.sh -m scripts.friction --seed 0 8167 39205 --jobs 4 --out rerun/friction.json
bash scripts/offline_autonomy.sh -m scripts.novel_assembly --jobs 4 --out rerun/novel
.venv/bin/python -m scripts.autonomy_report
```

기존 실험을 포함한 전체 개발 환경에서 `python -m pytest -q`로 246개를 검사했다. 배포 폴더에는 새 실행 경로에 해당하는 테스트를 담았다. 런타임 검증을 먼저 하고 같은 가상환경에 pytest를 추가해 실행할 수 있다.

```bash
uv pip install --python .venv/bin/python pytest==9.2.0
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests
```

아래는 기존 학습 데이터와 GPU 캐시가 있는 개발 PC에서만 필요한 절차다. 전체 학습에는 Python 3.11과 `scripts/requirements-dm05.txt`, 기존 `runs/table/lerobot`, `runs/fit/lerobot`, `results/earth_dual/dual.npz`가 필요하다. 가중치와 로그를 새 경로에 두고 원본을 보존한다. 추론용 압축본에 시연 데이터와 11GB OpenDM 캐시를 넣지 않았다.

```bash
source ~/.venvs/assembly-campaign41/bin/activate
export ASSEMBLY_PYTHON="$(command -v python)" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m assembly.unified_train --output rerun/base.npz
bash scripts/offline_autonomy.sh -m assembly.adapt --source rerun/base.npz --output rerun/unified.npz --jobs 4
cmp rerun/unified.npz runs/autonomy/unified.npz
ASSEMBLY_DEVICE=cuda bash scripts/offline_autonomy.sh -m scripts.assemble '위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘' --index 815 --dm05 --out rerun/opendm.json
```

기준 NPZ의 SHA-256은 `0f48b493c97500cefc1308ae8670da1a9e049772ab3fb9f6892ecd8ce399efca`다. 같은 개발 환경에서 재학습한 NPZ와 보정 로그까지 일치했다. 물리 엔진이나 부동소수점 환경이 바뀌면 재실행에서 차이가 날 수 있다.
