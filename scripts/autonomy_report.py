"""Cross-check stored trial provenance and render a standalone, local Korean report."""

import json
from collections import Counter
from html import escape

from assembly.autonomy_eval import CHALLENGE, PROMPT_SHA, catalog
from assembly.scene import ROOT
from assembly.unified_model import DEFAULT, fingerprint

OUT = ROOT / "results/autonomy"
SEEDS = (0, 8167, 39205)


def read(name):
    return json.loads((OUT / name).read_bytes())


def require(flag):
    if not flag:
        raise ValueError("inconsistent logs")


def validate():
    from assembly.autonomy_eval import evidence
    from Benchmark.autodex.__main__ import verify

    digest = fingerprint(DEFAULT)
    dex = verify(OUT / "dex", 1)
    require(dex["identity"]["weights"] == digest)
    suite = read("suite/report.json")
    require(evidence(OUT / "suite/episodes.jsonl", ROOT.parent / "task") == suite)
    clips = catalog(ROOT.parent / "task")
    strict = read("friction.json")
    require(
        strict["source"] == fingerprint(ROOT / "scripts/friction.py") and strict["model"] == digest
    )
    rows = {(r["code"], r["index"]): r for r in strict["rows"]}
    require(len(rows) == len(strict["rows"]) == len(SEEDS) * len(clips))
    for k, c in clips.items():
        for seed in SEEDS:
            r = rows[k, seed]
            require(r["model_sha256"] == digest and not r["welds"])
            if c["scored"]:
                require(type(r["success"]) is bool)
                if r["success"]:
                    require(r["matched"] == r["needed"] and r["seconds"] > 0)
                    if r["phase"] != "buttons":
                        require(
                            r["min_force_n"] > 0
                            and r["pressure_samples"]
                            and r["phase"] == "verify"
                            and not r["collision"]
                        )
                    if k == "08":
                        require(r["disturbance"]["shift_mm"] > 150)
            else:
                require(r["success"] is None)
    require(sum(bool(r["success"]) for r in rows.values()) == strict["passed"])
    require(sum(c["scored"] for c in clips.values()) * len(SEEDS) == strict["total"])
    independent = read("independent.json")
    require(
        independent["sha256"] == digest
        and independent["challenge"] == fingerprint(CHALLENGE) == PROMPT_SHA
    )
    for path, sha in independent["files"].items():
        require(fingerprint(ROOT / path) == sha)
    actual = Counter()
    cases = [
        *json.loads(CHALLENGE.read_bytes()),
        {
            "prompt": "작업대의 부품 세 개를 모두 조립해 줘",
            "expected": ["satellite_join", "panel_mount", "part_fit"],
        },
    ]
    for j, (q, r) in enumerate(zip(cases, independent["results"], strict=True)):
        require(
            r["requested"] == q["prompt"]
            and r["index"] == 93020 + j
            and r["model_sha256"] == digest
        )
        plan = q["expected"]
        if not plan:
            actual["negative"] += 1
            actual["refused"] += int(
                not r["success"] and not r["steps"] and not r["monitored_ticks"] and not r["plan"]
            )
        elif plan[0] in ("case:41", "case:W0"):
            actual["unscored"] += 1
            actual["explored"] += int(
                r["plan"] == plan
                and r["success"] is None
                and r["reason"] in ("exploration", "paths")
                and r["monitored_ticks"] > 0
            )
        else:
            actual["tasks"] += 1
            actual["completed"] += int(
                r["plan"] == plan and r["success"] is True and r["monitored_ticks"] > 0
            )
    require(actual == independent["summary"])
    novel = read("novel/report.json")
    require(
        novel["model_sha256"] == digest
        and novel["planner"] == fingerprint(ROOT / "scripts/goal_assembly.py")
    )
    require(novel["evaluator"] == fingerprint(ROOT / "scripts/novel_assembly.py"))
    require(len({tuple(sorted(r["inventory"])) for r in novel["kits"]}) == 35)
    for r in novel["references"]:
        require(fingerprint(OUT / "novel" / r["file"]) == r["sha256"])
    free = read("novel/unassisted.json")
    require(free["sha256"] == digest and len(free["rows"]) == 3)
    for j, r in enumerate(free["rows"]):
        require(fingerprint(OUT / f"novel/reference_{j}.npz") == r["reference_sha256"])
        require(r["passed"] and r["geometry"]["matched"] == 4)
    ablated = read("constraints.json")
    require(
        ablated["model_sha256"] == digest
        and all(not r["max_active_welds"] for r in ablated["rows"])
    )
    return rows, clips, actual, dex, novel["totals"]


def render():
    rows, clips, actual, dex, goals = validate()
    table = ""
    for k, c in clips.items():
        cells = ""
        for seed in SEEDS:
            r = rows[k, seed]
            cls = "warn" if r["success"] is False else "pass" if r["success"] else "explore"
            label = (
                "완료" if r["success"] else "탐색" if r["success"] is None else escape(r["reason"])
            )
            cells += f'<td class="{cls}">{label} <span>{r["seconds"]:.1f}초</span></td>'
        raw = escape(c["file"])
        table += (
            f'<tr><td><a href="../../../task/{raw}">{k}　{escape(c["title"])}</a></td>{cells}</tr>'
        )
    scored = [r for r in rows.values() if r["success"] is not None]
    yes = sum(r["success"] for r in scored)
    fast = sum(r["success"] and r["seconds"] <= 120 for r in scored)
    hard = [r for r in scored if not r["success"]]
    reasons = ", ".join(
        f"{x['code']}번 {x['index']}번 배치에서 {escape(x['reason'])}" for x in hard
    )
    cells = [rep["community"]["a0912_markerless"]["cells"] for rep in dex["reports"].values()]
    total = sum(c["k"] for pair in cells for c in pair.values())
    doc = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A0912 독립 실행 기록</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f9;color:#152b40;font-family:"Malgun Gothic",system-ui,sans-serif;line-height:1.65;word-break:keep-all}}
main{{max-width:1040px;margin:0 auto;padding:38px 22px}} header{{background:#0d2235;color:white}}header main{{padding:40px 22px}}header p{{color:#d1e0ec}}h1,h2{{letter-spacing:-.042em;line-height:1.32}}h1{{font-size:clamp(28px,4vw,44px);margin:10px 0}}h2{{margin:32px 0 9px}}header b{{color:#64dbc6;letter-spacing:.07em}}video{{width:100%;border-radius:12px;background:#0d2235}}article{{background:white;border:1px solid #dae2e9;border-radius:12px;padding:18px}}section{{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));margin-bottom:24px}}article b{{display:block;color:#006958;font-size:30px}}a{{color:#075992;text-underline-offset:4px}}.tab{{overflow:auto;border-radius:10px}}table{{border-collapse:collapse;min-width:735px;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:11px 15px;text-align:left;border-bottom:1px solid #e1eaf0;background:white}}th{{background:#112d45;color:white}}.pass{{color:#006756}}.warn{{color:#aa301e;font-weight:bold}}.explore,span{{color:#526780}}span{{margin-left:7px}}code{{overflow-wrap:anywhere;word-break:break-all}}footer{{margin-top:26px;border-top:1px solid #c4d3dc;padding-top:16px;color:#485c70}}.tag{{color:#176956;font-weight:700}}.poster{{display:none}}
@page{{size:A4;margin:14mm 14mm 14mm}}
@media print{{body{{-webkit-print-color-adjust:exact;print-color-adjust:exact;font-size:11px}}main,header main{{padding:10px 14px}}header h1{{font-size:23px}}header p{{margin:3px 0}}h2{{font-size:16px;margin:18px 0 8px}}section{{grid-template-columns:repeat(4,1fr);gap:6px;margin-bottom:10px}}article{{font-size:9px;padding:8px}}article b{{font-size:21px}}video{{display:none}}.poster{{display:block;width:100%}}.page{{break-before:page;padding-top:6px}}table{{min-width:0;font-size:10px}}td,th{{padding:4px 7px}}.tab{{overflow:visible}}p{{margin:6px 0}}footer{{font-size:9px; margin-top:14px}}}}</style>
<header><main><b>DOOSAN A0912　 /　 MUJOCO 4.1.0</b>
<h1>로봇이 혼자 끝낸 작업은 어디까지일까?</h1><p>AprilTag와 위치 표시판을 제거하고 네트워크와 표준 입력을 차단했다. 고정형 한 팔과 V자형 두 팔을 시뮬레이션했다.</p></main></header>
<main><section>
<article>격리 환경에서 작업 완료<b>{actual["completed"]} / {actual["tasks"]}</b>지시 거부 {actual["refused"]}건 · 탐색 {actual["explored"]}건 별도</article>
<article>세 부품 자동 순서 결정<b>{goals["kits"]} / 35</b>7종에서 3종을 고른 모든 조합</article>
<article>DexBench 배치 변환 시험<b>{total} / 240</b>A0912 전용 로컬 평가</article>
<article>사용자 과제의 마찰 파지·버튼<b>{yes} / {len(scored)}</b>120초 이내 {fast}건</article></section>
<img class="poster" src="preview.jpg" alt="A0912 패널 조립 시뮬레이션"><video controls poster="preview.jpg" preload="metadata" src="A0912-autonomous.mp4"></video>
<p>시뮬레이션 화면을 2배속으로 재생한다. 본체·패널·커넥터는 같은 작업대의 개별 지그에 장착한다.</p>
<h2>외부 도움 없이 실행했는가?</h2>
<p>별도 설치한 Python에 실행 코드와 로봇 파일, 통합 가중치 한 벌만 넣었다. 한국어 지시와 배치 번호를 줬다. 훈련 데이터와 정답 목록은 실행 폴더에서 뺐다. 새로운 목표 영상 3개는 별도로 실행해 설계 좌표와 모두 일치하는지 확인했다.</p>
<h2>결과를 바꾼 두 가지 실패</h2>
<p>새 센서는 손잡이와 부품 중심이 달라 10회 모두 안착에 실패했다. 훈련에서 여러 보정 계수를 시험하고 별도 배치에서 검증했다. 선택된 계수로 보류한 같은 배치를 다시 돌려 10회 모두 안착시켰다.</p>
<p>기존 이송 제어기에서 임시 고정을 끄자 큐브 20종이 모두 들리지 않았다. 버튼 4종만 성공했다. 아래 표는 손가락으로 옆면을 잡고 실제 접촉력을 검사하는 새 제어기를 사용했다. 08번은 블록을 150mm 넘게 밀어낸 뒤 복구한다. 뒤집힘과 통로 차단을 함께 재현한 기존 실험에는 고정 보조가 사용됐다.</p>
<h2 class="page">원본 영상 26개와 대응하는 시뮬레이션</h2>
<p>과제 이름을 누르면 원본 영상이 열린다. 영상 속 배치를 수동으로 재구성했다. 0은 기준 배치, 8167은 개발에 쓴 배치, 39205는 추가 시험 배치다. 숫자는 시뮬레이션 시간이다. 41번과 W0는 성공률에서 제외했다.</p>
{f'<p class="warn">{reasons}</p>' if reasons else ""}
<div class="tab"><table><thead><tr><th>과제와 원본 영상</th><th>0</th><th>8167</th><th>39205</th></tr></thead><tbody>{table}</tbody></table></div>
<h2>시험 범위</h2><p>DexBench v1 제조 조건의 공간 변동을 A0912에 맞춰 변환했다. 사각 핀과 커넥터를 각각 120회 삽입했다. 원본 RBY1·Wuji 환경의 공식 점수로 사용할 수 없다. 지시 문법, 부품 형상과 카메라 보정값을 알고 있는 환경이다.</p>
<p><a href="independent.json">독립 실행 기록</a>　<a href="friction.json">마찰 파지</a>　<a href="constraints.json">고정 제거 대조</a>　<a href="dex/report.json">DexBench 집계</a>　<a href="adapt.json">보정 학습</a>　<a href="novel/report.json">새 조합</a>　<a href="../../AUTONOMY.md">재현 안내</a></p>
<footer>학습 가중치 SHA-256　<code>{fingerprint(DEFAULT)}</code></footer></main></html>"""
    (OUT / "index.html").write_text(doc, encoding="utf-8")
    print("completed", yes, "within 120s", fast, "independent", actual, "failures", reasons)


if __name__ == "__main__":
    render()
