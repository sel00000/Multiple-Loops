# OreSat 1U 외형 모델 · MuJoCo

![MuJoCo에서 본 조립체](satellite.png)

이 폴더에서 Python으로 실행합니다. XML과 STL은 같은 폴더에 둡니다.

```sh
python -m pip install mujoco numpy
python run.py --spin
```

- 정지 상태로 열려면 `python run.py`, 패널 한 장만 보려면 `python run.py --panel`을 실행합니다.
- `python run.py --check`는 화면 없이 두 모델의 질량, 5초간의 등속 이동과 회전, 임시 평면 위 2초 낙하와 정지 상태를 검사합니다.
- Python 3.12와 MuJoCo 4.1.0에서 확인했습니다. macOS에서 뷰어를 열 때는 python 대신 mjpython을 사용합니다.

## 모델 범위

`satellite.xml`은 무중력 공간의 자유 강체입니다. 중심은 프레임 중앙이고 길이 단위는 m입니다. 본체 이름은 oresat_1u, 자유 관절은 oresat_1u_free입니다. 4개 패널은 panel_px, panel_nx, panel_py, panel_ny로 고정되어 있습니다. 회전 옵션은 초기 각속도 0.45 rad/s를 줍니다. 궤도 운동, 내부 전자장치, 안테나와 발전 기능은 구현하지 않았습니다.

프레임 레일 기준 100 × 100 × 113.5 mm입니다. 측면 패널은 바깥으로 돌출됩니다. 프레임 원점을 각 면 중심에 두고 PCB 중심을 축에서 53.823 mm 떨어뜨렸습니다. 덮개 두께는 1.6 mm로 가정했습니다. 서로 다른 시기의 공개 설계를 조립한 근사 모델이며 실제 비행체의 체결 공차는 검증하지 않았습니다.

전체 질량 1 kg과 대각 관성 (0.00191, 0.00191, 0.001667) kg·m²은 균질 직육면체 기준 추정치입니다. 실측값이 있으면 satellite.xml의 inertial을 교체합니다. 패널 질량은 이 값에 포함됩니다. `panel.xml`은 독립적인 83 × 100 × 1.646 mm PCB와 태양전지 2개를 합계 35 g으로 가정합니다. 접촉은 레일, 덮개, 기판, 셀의 상자로 근사하므로 작은 구멍과 세부 절삭면은 접촉 판정에서 생략됩니다.

## 출처와 재생성

Portland State Aerospace Society © 2018–2021, 2025. CERN-OHL-S v2, 태양광 모듈은 v2 이후 버전도 허용합니다. 원문과 고지는 source/LICENSE, source/frame.md, source/solar.md에 있습니다. 보증 없이 제공됩니다.

2026-12-14에 MuJoCo용으로 메시 변환, 색상 지정, 조립 및 물리 속성 설정을 했습니다.

- [OreSat Solar Hardware](https://github.com/oresat/oresat-solar-hardware/tree/2be97dc431706d57386c4c4c96ae98f98445a45f/solar-module-1u-gaas)의 GaAs 기판 원본을 source에 포함했습니다. 같은 커밋을 사용한 작업 폴더의 기존 models/scene.xml에서 oresat_board를 board.stl로 내보내고 oresat_panel의 geom을 panel_geoms.xml로 추출했습니다. 셀과 배선은 단순화한 표현입니다.
- [OreSat Structure](https://github.com/oresat/oresat-structure/tree/4c02299f908e8b60afd23ca562b4ec418d51ce56)의 구버전 Frames/build/1U STEP 3개와 Endcap/build의 1U DXF 2개를 사용했습니다.
- `python build.py`는 포함된 메시와 panel_geoms.xml에서 두 XML을 다시 생성합니다. 프레임과 덮개 메시도 재생성하려면 먼저 `python -m pip install cadquery-ocp-novtk trimesh scipy ezdxf shapely mapbox-earcut` 후 `python convert.py`와 `python caps.py`를 차례로 실행합니다.
