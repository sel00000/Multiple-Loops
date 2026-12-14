# A0912 제조 과제 공간 변동 시험

이 시험은 DexBench v1의 고정 조건을 A0912에 옮겨 실행한다. 결과는 로컬 MuJoCo 실험에만 적용된다. 원본 Isaac Sim 환경의 공식 점수나 순위를 산출하지 않는다.

## 실행과 검증

저장소 루트에서 실행한다. 기존에 학습한 `runs/autonomy/unified.npz`와 `unified.json`이 필요하다. 가중치를 수정하거나 외부 서비스를 호출하지 않는다.

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m Benchmark.autodex --jobs 4
python -m Benchmark.autodex --verify
python -m Benchmark.autodex --replay --jobs 4
```

- 첫 명령은 240회 실행해 `results/autonomy/dex/episodes.jsonl`과 `report.json`을 남긴다. 이미 결과가 있다면 `--output`으로 별도 디렉터리를 지정한다. 완료된 행은 즉시 기록한다. 예외나 중단으로 전체 행이 없으면 유효한 점수를 발행하지 않는다. 지시 거절이나 물리적 조립 실패도 분모에 포함한다.
- `--verify`는 시뮬레이터를 돌리지 않고 원본, 모델, 로컬 실행 코드와 로봇 파일의 해시를 확인한다. 매 행의 지시, 원본 조건, 인덱스, 변환된 배치와 모델 해시를 비교한다. 집계를 다시 계산해 로그 해시와 함께 보고서와 대조한다.
- `--replay`는 위 검사 후 전부 새 프로세스에서 실행해 각 행의 기록까지 정확히 대조한다. 부동소수점 환경이 다르면 차이를 보고할 수 있다. 로컬 해시만으로 로그와 보고서가 함께 조작되는 경우까지 판별할 수는 없다.

## 원본에서 가져온 항목

[DexBench](../DexBench-main/README.md)의 채점 스크립트와 필요한 Python 모듈, m1·m2 동결 목록과 v1 행 목록은 로컬 DexBench-main에서 수정 없이 발췌했다. [NOTICE](../DexBench-main/NOTICE)와 [Apache-2.0](../DexBench-main/source/dexbench_arena/LICENSE)을 함께 보관한다. 데이터에는 별도 조건이 적용된다. 원본 파일을 보관한 이웃 프로젝트의 `Benchmark/rigs/conditions`에서 JSONL 네 개를 복사해 원본이 지정한 `outputs/db_conditions` 상대 경로에 두었다. [upstream.sha256](upstream.sha256)에 파일별 해시가 있다.

`frozen.load_frozen_set`이 JSONL마다 원본 SHA-256 및 120행을 확인한다. `version_pin`으로 원본 버전 파일을 다시 만들고 바이트 단위로 대조한다. `pinned_version_rows`로 m1, m2 각각 train, ga_s에서 60행씩 선택한다. train은 원본의 공간 범위 명칭이다. 네 조건 모두 이 실행에서는 평가 전용이다. 각 조건의 0부터 시작하는 행 번호는 0, 1, 4, 5, …, 116, 117이다.

원본 `score_benchmark_cells.score`가 행과 변동값을 검사하고 조건별 성공률, Beta(k+1, n−k+1) 사후분포의 양쪽 꼬리 2.5%씩을 뺀 95% 구간과 과제별 성공률의 산술 평균을 계산한다. 로컬 매니페스트에서 `community.a0912_markerless`로 구분한다. 원본의 물체 이름과 변동값은 어떤 원본 행을 사용했는지 나타낸다. `complete`는 이 매니페스트에 따라 행을 모두 채점했다는 뜻이다.

## A0912에 맞춘 변경

| 원본 과제 | 시작점 및 목표점 이동량 | 실제 조립 | X, Y 배율 |
|---|---|---|---|
| m1 세제 서랍 | drawer.pose, washer.pose 각 XY | 사각 핀 삽입 | 0.35, 0.17 |
| m2 S2 커넥터 | plug.tape_spot XY, 목표 이동량 0 | 직사각형 커넥터 삽입 | 1.6, 0.85 |

두 기준점은 미터 단위로 (0.60, −0.145, 0.12), (0.60, 0.145, 0.12)다. 각 기준점 XY에 표의 이동량을 더하고 원본 베이스 XY를 뺀 뒤 원본 베이스 회전각의 반대 방향으로 회전한다. 이 위치와 기준점 간 차이에 표의 배율을 곱해 기준점에 더한다. 두 분할에 같은 배율을 쓴다. 베이스는 실제로 움직이지 않는다. 물체 자체의 회전과 서랍 질량은 적용하지 않는다. m1 train 0행의 원본 시드는 173535이며 변환한 두 점의 XY는 약 (0.600450, −0.142550), (0.602211, 0.136132)다.

환경 생성에만 부품과 두 점을 사용한다. 두 과제의 한국어 지시는 로컬에서 각각 하나씩 정해 학습 예문에서 제외했다. 로봇은 A0912와 2F-85이며 중력이 있는 작업대에서 표식 없는 RGB-D 관측을 요청한다. 제어 주기는 0.1초이며 한 주기마다 0.0005초씩 200회 물리를 갱신한다. 원본 작업 시간 제한과 원본 성공 판정은 적용하지 않는다. 로컬 실행기가 종료하고 `assembly.episodes.Score`가 파지, 들어 올리기, 정렬, 안착, 해제와 안정 상태를 검사한다.
