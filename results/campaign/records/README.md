# 단팔 실험 원본 기록 · Single-arm experiment records

| 파일 · File | 용도 | Use |
|---|---|---|
| `expert_*_train_0_8.json` | 작업 6종의 전문가 시연 각 8회 | 48 training episodes across six tasks |
| `practice_*.json` | 같은 검증 배치 3개에서 정책 후보 3개를 비교 | Three policies on three matched validation layouts per task |
| [panel_checks.jsonl](panel_checks.jsonl) | 패널 시연 수동 점검 9건. 태그 깊이 검사 실패 1건 포함 | Nine diagnostic runs, including a tag depth failure. Excluded from reported success rates. |

[정책 선택 코드 · Selection logic](../../../assembly/experience.py) · [재검증 테스트 · Tests](../../../tests/test_multiple_loops_release.py)

한국어 지시 108건은 [색상 표식](../language.json)과 [AprilTag](../language_tags.json)에 54건씩 있습니다. 별도 실험의 시험 기록은 [ACT](../act.json), [실시간 모방학습](../live-test.json), [DM0.5](../native.json)를 참고하세요.

The two language reports contain 54 trials each. The nine diagnostic runs here are separate from both reports. Each JSONL line retains the original file name and its full record.
