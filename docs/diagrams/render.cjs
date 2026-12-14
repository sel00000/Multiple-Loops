// Rebuild the bilingual figures from the committed trial logs and model metadata.
// Run "npm ci" in this directory, then set CHROME_BIN and run "node render.cjs".
const fs = require('node:fs')
const assert = require('node:assert/strict')
const puppeteer = require('puppeteer-core')
process.chdir(__dirname)
const read = p => JSON.parse(fs.readFileSync('../../' + p, 'utf8'))
const log = p => read('results/autonomy/' + p + '.json')
const adapt = log('adapt'), suite = log('suite/report'), friction = log('friction')
const independent = log('independent'), meta = read('runs/autonomy/unified.json')
const scores = log('dex/report'), demos = meta.demonstrations
const dex = fs.readFileSync('../../results/autonomy/dex/episodes.jsonl', 'utf8').trim().split('\n').map(x => JSON.parse(x))
const table = read('results/campaign/lerobot.json'), pair = read('results/campaign/lerobot_pair.json')
const fast = friction.rows.filter(e => e.success && e.seconds <= 120).length
for (const hash of [independent.sha256, friction.model, scores.identity.weights, adapt.sha256]) {
  assert.equal(hash, meta.sha256)
}
assert.deepEqual([demos.table, demos.pair, table.frames_verified, pair.frames_verified], [48, 96, 4272, 43104])
assert.deepEqual([friction.passed, friction.total, fast, Object.keys(suite.clips).length], [72, 72, 51, 26])
assert.deepEqual([independent.summary.completed, independent.summary.refused, independent.summary.explored], [36, 12, 2])
assert.equal(dex.length, 240)
const ink = '#102940', muted = '#41576D', light = '#D3DEE6', gray = '#5D7387'
const blue = '#2255C5', teal = '#007763', amber = '#9A4C08', purple = '#6441AF'
const tint = { [blue]: '#EFF4FF', [teal]: '#E9F8F3', [amber]: '#FFF4E5', [purple]: '#F5F1FF', [ink]: '#F1F5F8' }
const W = 1600, H = 900
let lang, svg, pages
const tr = (ko, en) => lang === 'ko' ? ko : en
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const box = (x,y,w,h,fill,stroke='none',r=16) => {
  svg += `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>`
}
function text(x,y,value,size=24,weight=500,color=ink,limit=1500,anchor='start',mono=false) {
  svg += '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="'+color+'" data-limit="'+limit+
    '" font-size="'+size+'" font-weight="'+weight+'"'+(mono?' font-family="Ubuntu Sans Mono,DejaVu Sans Mono,monospace"':'')+'>'+esc(value)+'</text>'
}
function path(d,color=gray,tip=false,weight=3) {
  svg += '<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="'+weight+'" stroke-linejoin="round" stroke-linecap="round"'+(tip?' marker-end="url(#tip)"':'')+'/>'
}
function arrow(x,y,X,Y) {path('M'+x+' '+y+' L'+X+' '+Y,gray,true)}
function dot(x,y,r,c) {svg += '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'}
function card(x,y,w,h,c,tag,title,lines,dark=false) {
  box(x,y,w,h,dark?ink:tint[c])
  box(x+23,y+24,7,20,dark?'#63ECD0':c,'none',2)
  text(x+42,y+41,tag,20,700,dark?'#86F4DB':c,w-58)
  text(x+23,y+83,title,29,750,dark?'white':ink,w-46)
  lines.forEach((l,i) => text(x+23,y+122+32*i,l,23,500,dark?'#DEEBF5':muted,w-46))
}
function begin(name,idx,title,desc) {
  svg='<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="name desc" lang="'+lang+'" width="1600" height="900" viewBox="0 0 1600 900" font-family="Ubuntu Sans,Noto Sans KR,Arial,sans-serif"><title id="name">'+esc(title)+'</title><desc id="desc">'+esc(desc)+'</desc>'+
    '<defs><marker id="tip" orient="auto" markerWidth="7" markerHeight="7" refX="6.5" refY="3.5"><path d="M1 1 L6 3.5 L1 6" fill="none" stroke="'+gray+'" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>'
  box(0,0,W,H,'white','none',0)
  box(56,37,74,50,ink,'none',11)
  text(93,72,'p1',33,800,'white',65,'middle')
  text(153,74,title,44,750,ink,1090)
  text(1544,72,'A0912   /   0'+idx+'  —  04',23,650,blue,275,'end',true)
  text(57,134,desc,26,500,muted,1482)
  path('M56 167 H1544',light,false,2)
  pages.push({name, title, desc})
}
function finish(foot,source) {
  path('M56 796 H1544',light,false,2)
  text(56,851,foot,23,600,ink,1025)
  text(1544,851,source,20,550,gray,435,'end',true)
  pages.at(-1).svg = svg+'</svg>'
}
function architecture() {
  begin('architecture',1,tr('자율 조립 시스템 구조','Assembly system architecture'),
    tr('한국어 지시를 해석한 뒤 작업에 맞는 제어기를 선택합니다. 세 경로 모두 AprilTag 없이 MuJoCo에서 실행됩니다.',
       'A Korean instruction selects one of three controllers. All three run in MuJoCo without AprilTags.'))
  card(56,201,375,169,ink,tr('입력','INPUT'),tr('한국어 지시','Korean instruction'),
    [tr('작업 순서 또는 부품 개수','Named steps or a part count'),tr('선택 입력 · 작업대 또는 목표','Optional scene or goal')])
  card(56,399,375,171,ink,tr('실행 진입점','ENTRY POINT'),'scripts.assemble',
    [tr('문법 검사와 의도 추정','Parse and check intent'),tr('개수 지시는 관측 후 계획','Plan count goals from vision')],true)
  card(56,599,375,169,ink,tr('동결된 가중치','FROZEN WEIGHTS'),'unified.npz',
    [tr('명령 선택과 운동 정책','Intent and motion policies'),tr('JSON으로 해시 대조','Verify against JSON digest')])
  arrow(243,371,243,394)
  arrow(243,598,243,575)
  path('M431 484 H475 M475 285 V684')
  dot(475,484,6,gray)
  const rows = [
    [blue,tr('단팔   /   10 Hz','SINGLE ARM   /   10 Hz'),tr('RGB-D로 부품 선택','RGB-D part selection'),
     tr('상위 정책이 다음 행동을 제안','The executive proposes an action'),tr('운동 정책이 부품을 독립적으로 선택','The motor policy selects a part'),
     tr('두 정책의 선택이 일치할 때','WHEN THE POLICIES AGREE'),tr('역기구학과 재관측','IK and visual feedback'),
     tr('89시점 경로를 관절 명령으로 변환','Convert 89 poses to joint commands'),tr('배치 후 확인하고 남은 순서 재계획','Check placement and replan count goals')],
    [teal,tr('V자 양팔   /   25 Hz','V-FRAME PAIR   /   25 Hz'),tr('첫 RGB 영상과 관절 상태','Initial RGB and joint state'),
     tr('두 블록과 소켓 위치를 검출','Locate both blocks and sockets'),tr('팔별 다항 회귀로 동작 추정','Predict actions with per-arm regressors'),
     tr('동시 삽입','PAIRED INSERTION'),tr('449시점 개루프 제어','449 open-loop steps'),
     tr('첫 관측으로 두 팔의 동작을 결정','Predict both arms from one view'),tr('삽입 깊이와 해제 후 안정성 검사','Check depth and stability after release')],
    [purple,tr('큐브와 버튼   /   task','CUBES AND BUTTONS   /   task'),tr('목표와 현재 장면 비교','Goal and current scene'),
     tr('여러 시점의 RGB-D로 배치 추정','Estimate layout from RGB-D views'),tr('장애물과 지지 관계로 순서 결정','Plan around obstacles and supports'),
     tr('장면 갱신','SCENE UPDATE'),tr('마찰 파지 또는 누르기','Friction grasp or press'),
     tr('이송 후 재관측하고 필요하면 다시 파지','Observe after moves and regrasp if needed'),tr('큐브 위치 또는 버튼 상태 확인','Check cube poses or button states')]
  ]
  rows.forEach(([c,a,b,d,e,f,g,h,i],j) => {
    const y=201+j*199
    arrow(475,y+84,514,y+84)
    card(519,y,474,169,c,a,b,[d,e])
    arrow(994,y+84,1046,y+84)
    card(1051,y,493,169,c,f,g,[h,i])
  })
  finish(tr('해석이 불확실하거나 두 정책이 다른 부품을 선택하면 동작을 보류합니다.','Uncertain instructions or conflicting part selections halt execution.'),'scripts/assemble.py')
}
function pipeline() {
  begin('pipeline',2,tr('전문가 시연에서 정책까지','From demonstrations to a policy'),
    tr('단팔과 양팔의 관측·행동을 에피소드별로 저장하고, 서로 다른 제어 주기를 유지한 채 학습합니다.',
       'The two robots keep their own observation formats and control rates throughout training.'))
  const tableRow=[
    [tr('단팔   /   전문가 시연','SINGLE ARM   /   EXPERT'),tr('6가지 작업 × 8회','6 tasks × 8 trials'),tr('역기구학으로 생성한 48개 시연','48 episodes from scripted IK'),tr('한 시연에 89시점','89 steps per episode')],
    ['LeRobot v3   /   10 Hz',tr('4,272프레임','4,272 frames'),tr('상단 RGB-D와 관절 상태','Overhead RGB-D and joint state'),tr('7차원 행동과 목표 TCP 기록','7D actions and target TCP poses')],
    [tr('단팔 정책 학습','SINGLE-ARM FIT'),tr('공통 궤적 기저','Shared trajectory basis'),tr('접근점과 안착점으로 최소제곱 회귀','Least squares from pick and seat anchors'),tr('TCP 위치와 그리퍼 명령 예측','Predict TCP position and grip commands')]]
  const pairRow=[
    [tr('V자 양팔   /   전문가 시연','V-FRAME PAIR   /   EXPERT'),tr('동시 삽입 96회','96 paired insertions'),tr('블록 두 개를 각 소켓으로 이동','Move two blocks into matching sockets'),tr('한 시연에 449시점','449 steps per episode')],
    ['LeRobot v3   /   25 Hz',tr('43,104프레임','43,104 frames'),tr('전방 RGB와 두 팔의 관절 상태','Head RGB and both arms’ joint states'),tr('두 그리퍼를 포함한 14차원 행동','14D actions including both grippers')],
    [tr('양팔 정책 학습','DUAL-ARM FIT'),tr('팔별 행동복제','Per-arm imitation'),tr('첫 관측에서 물체와 소켓 위치 추출','Extract block and socket locations'),tr('다항 회귀로 두 팔의 명령열 학습','Learn action sequences by regression')]]
  ;[tableRow,pairRow].forEach((row,r) => {
    const y=197+201*r
    row.forEach(([a,b,c,d],i) => {
      const x=[56,550,1060][i]
      card(x,y,[438,454,484][i],169,r?teal:blue,a,b,[c,d])
      if(i) arrow(x-55,y+84,x-5,y+84)
    })
  })
  path('M1544 281 H1571 V681 H1550',gray,true)
  path('M1544 482 H1571')
  dot(1571,482,5,gray)
  card(56,599,438,169,purple,tr('추가 입력','OTHER INPUTS'),tr('한국어 예문과 동작 시간','Korean text and timing'),
    [tr('지시문 예시와 부품 이름','Prompt examples and part names'),tr('기존 양팔 궤적의 단계별 시간 곡선','Phase timing from a prior dual policy')])
  arrow(495,683,545,683)
  card(550,599,454,169,purple,tr('언어와 동작','LANGUAGE AND MOTION'),tr('의도와 대상 분리','Intent and part selection'),
    [tr('문자 1~4그램과 부품 분류 신경망','Character n-grams and a part classifier'),tr('큐브 이송에 시간 곡선 사용','Reuse timing curves for cube moves')])
  arrow(1005,683,1055,683)
  card(1060,599,484,169,ink,tr('학습 후 별도 검증','SEPARATE VALIDATION'),'base.npz  →  unified.npz',
    [tr('센서 파지 보정 검증 후 새 버전 저장','Validate sensor correction before export'),tr('시연별 해시와 이력을 JSON으로 보관','Record demo hashes and model lineage')],true)
  finish(tr('task 영상 26개는 평가 과제를 정의하는 데 사용했습니다. 학습 시연 144개와 구분합니다.','The 26 task clips define evaluation cases. The 144 training episodes come from simulation.'),'assembly/unified_train.py')
}
function adaptation() {
  begin('adaptation',3,tr('비대칭 센서의 삽입 오차 보정','Correcting an off-centre sensor grasp'),
    tr('센서 몸체와 손잡이의 중심 차이를 관측해 삽입 위치를 보정합니다. 이 과정에서는 보정 계수 하나만 바꿉니다.',
       'The offset between the housing and handle centres shifts the insertion target. Only one gain changes.'))
  const wins = rows => rows.filter(r => r.success).length
  assert.equal(adapt.gain,1)
  box(56,203,522,550,tint[blue])
  text(85,249,tr('01   /   훈련 배치 4개','01   /   FOUR TRAINING LAYOUTS'),21,750,blue,462)
  text(85,303,tr('후보별 성공 횟수','Successes by gain'),33,750)
  text(85,347,tr('계수','Gain'),22,600,muted)
  text(539,347,tr('성공 / 시행','Pass / trials'),22,600,muted,150,'end')
  const gains = [-1,-0.5,0,0.5,1,1.5]
  gains.forEach((gain,i)=>{
    const y = 393+i*55, trials = adapt.train.filter(r=>r.gain===gain), n = wins(trials)
    assert.equal(trials.length,4)
    if (gain===adapt.gain) box(70,y-32,494,49,ink,'none',10)
    const col=gain===adapt.gain?'white':ink
    text(85,y,gain.toFixed(1),25,650,col,100,'start',true)
    for(let k=0;k<4;k++) box(196+k*53,y-20,44,21,k<n?(gain===1?'#70E6C8':blue):'#C9D8EE','none',5)
    text(538,y,n+' / 4',25,700,col,105,'end',true)
  })
  text(84,715,tr('4회 모두 성공한 유일한 계수는 1.0입니다.','Only gain 1.0 passed all four trials.'),22,600,ink,465)
  arrow(579,477,634,477)
  box(640,203,421,550,tint[teal])
  text(668,249,tr('02   /   별도 검증 배치 4개','02   /   FOUR VALIDATION LAYOUTS'),21,750,teal,370)
  text(668,303,tr('같은 배치에서 비교','Paired validation'),33,750,ink,365)
  text(668,357,tr('보정 전','Base'),23,600,muted)
  text(906,357,tr('보정 후','Adjusted'),23,600,muted)
  text(668,423,wins(adapt.before)+' / 4',51,800,ink)
  arrow(821,405,878,405)
  text(906,423,wins(adapt.after)+' / 4',51,800,teal)
  path('M668 468 H1032','#BBDBD2',false,2)
  text(668,526,tr('저장 조건','Save only if'),26,750,teal)
  const items=tr(['훈련에서 유일한 만점 후보','검증 4회 모두 성공','기존 모델보다 성공 횟수 증가'],['One perfect training candidate','All four validation trials pass','More successes than the base'])
  items.forEach((s,i)=>{
    path('M670 '+(577+56*i)+' l6 6 12 -15',teal,false,4)
    text(701,584+56*i,s,22,550,ink,337)
  })
  arrow(1062,287,1117,287)
  card(1122,203,422,169,ink,tr('03   /   승인','03   /   APPROVED'),'unified.npz',
    [tr('새 버전과 이전 해시 저장','Write a new version and parent hash'),tr('원본 base.npz 유지','Keep base.npz unchanged')],true)
  card(1122,395,422,169,teal,tr('04   /   동결 후 시험','04   /   FROZEN TEST'),'0 / 10   →   10 / 10',
    [tr('보류한 동일 배치 10개에서 재시험','Retest on 10 held-out layouts'),tr('시험 중 가중치 변경 없음','No updates during testing')])
  arrow(1333,372,1333,390)
  card(1122,588,422,165,amber,tr('저장 조건 미충족 시','IF VALIDATION FAILS'),tr('기존 버전 유지','Keep the base version'),
    [tr('동점 또는 검증 실패 시 중단','Stop on a tie or validation failure'),tr('새 가중치를 저장하지 않음','No new weights are written')])
  path('M1061 663 H1117',gray,true)
  finish(tr('센서의 규격은 알려져 있었습니다. 센서 전용 운동 시연은 학습에 쓰지 않았습니다.','Sensor geometry was known. Training included no sensor motion demonstration.'),'results/autonomy/adapt.json')
}
function evaluation() {
  begin('evaluation',4,tr('독립 실행과 평가 범위','Independent execution and evaluation'),
    tr('동일한 가중치로 세 가지 시험을 진행했습니다. 시험마다 입력과 판정 기준이 달라 성공률을 합산하지 않습니다.',
       'The same weights were used in three separate tests. Each test has its own inputs and scoring rules.'))
  for(const task of ['m1','m2']) for(const cell of ['train','ga_s']) {
    const rows=dex.filter(r=>r.case.task===task && r.case.cell===cell)
    assert.equal(rows.length,60)
    assert.ok(rows.every(r=>r.result.success && r.result.model_sha256===meta.sha256))
  }
  const groups=[
    [blue,tr('독립 실행','ISOLATED PROCESS'),tr('한국어 지시 50개','50 Korean prompts'),
     tr('최소 설치 환경과 동결된 가중치','Minimal install and frozen weights'),tr('외부 API, 태그, 원격 조작 차단','No API, markers or teleoperation'),
     tr('제어기 실행 후 채점','Score after execution'),tr('실행기에는 명령과 배치 번호만 전달','Send only the prompt and layout ID'),tr('조작·거부·탐색으로 구분','Separate action, refusal and exploration'),
     tr('조작 36 / 36','36 / 36 completed'),tr('잘못된 지시 12 / 12 거부','12 / 12 invalid prompts refused'),tr('자유 탐색 2건은 미채점','2 explorations unscored'),'independent.json'],
    [teal,tr('작업 재현','TASK RECONSTRUCTION'),tr('영상 26개에서 과제 정의','26 reference clips'),
     tr('색상과 지지 관계를 수동으로 옮김','Manually transcribe colour and support'),tr('24개 채점 과제와 탐색 2개','24 scored tasks and 2 explorations'),
     tr('배치 3개에서 재실행','Replay on 3 layouts'),tr('큐브 위치와 안정성 또는 버튼 상태','Cube pose and stability or button state'),tr('물체 고정 보조 없이 파지','Grasp without object attachments'),
     tr('완료 72 / 72','72 / 72 completed'),tr('120초 안에 완료한 시행 51 / 72','51 / 72 within 120 simulated seconds'),tr('나머지 21회는 시간 초과 후 완료','21 completed after the time limit'),'friction.json'],
    [purple,tr('DexBench 조건 변환','DEXBENCH SPATIAL TRANSFER'),tr('A0912 공간 변동 시험','A0912 spatial test'),
     tr('m1은 사각 핀, m2는 커넥터','m1 square peg and m2 connector'),tr('베이스와 물체의 변위를 좌표 변환','Transform base and object offsets'),
     tr('조건 4개 × 60회','4 cells × 60 trials'),tr('두 작업에 train과 GA-S 적용','Use train and GA-S for both tasks'),tr('A0912의 삽입 성공 조건 적용','Apply the A0912 insertion criteria'),
     tr('로컬 240 / 240','240 / 240 local trials'),tr('로봇, 물체와 성공 조건 변경','Robot, objects and scoring differ'),tr('공식 DexBench 점수에서 제외','Unofficial A0912 evaluation'),'dex/report.json']
  ]
  groups.forEach(([c,a,b,d,e,f,g,h,i,j,k,l],r)=>{
    const y=201+r*199
    card(56,y,437,169,c,a,b,[d,e])
    arrow(494,y+84,542,y+84)
    card(547,y,467,169,c,tr('검사 방법','PROCEDURE'),f,[g,h])
    arrow(1015,y+84,1063,y+84)
    card(1068,y,476,169,c,l,i,[j,k])
  })
  finish(tr('모든 결과는 MuJoCo 4.1.0 시뮬레이션에서 측정했습니다. 실물 로봇 성능은 미검증입니다.','All results come from MuJoCo 4.1.0. Hardware performance remains untested.'),'results/autonomy/')
}

function mermaid(index) {
  const charts = [
    `flowchart TD
    command["${tr("한국어 지시","Korean command")}"] --> dispatch["scripts.assemble"]
    weights["unified.npz + JSON"] --> dispatch
    dispatch --> table["${tr("단팔 · RGB-D · 두 정책 일치","Single arm · RGB-D · policy agreement")}"]
    dispatch --> pair["${tr("양팔 · 첫 RGB와 관절 상태","Dual arms · first RGB and joints")}"]
    dispatch --> cases["${tr("블록과 버튼 · 목표와 현재 장면","Cubes and buttons · goal and scene")}"]
    table --> ik["${tr("역기구학 · 10 Hz · 재관측","IK · 10 Hz · re-observe")}"]
    pair --> bc["${tr("행동복제 · 25 Hz · 개루프","Imitation · 25 Hz · open loop")}"]
    cases --> plan["${tr("마찰 파지 또는 누르기","Friction grasp or press")}"]
    ik --> score["${tr("물리 결과 판정","Physical scoring")}"]
    bc --> score
    plan --> score`,
    `flowchart TD
    single["${tr("단팔 시연 48개","48 single-arm demos")}"] --> table["LeRobot v3 · 4,272 × 7D"]
    dual["${tr("양팔 시연 96개","96 dual-arm demos")}"] --> pair["LeRobot v3 · 43,104 × 14D"]
    table --> basis["${tr("공통 궤적 기저","Trajectory basis")}"]
    pair --> poly["${tr("팔별 다항 회귀","Per-arm regressors")}"]
    basis --> base["base.npz"]
    poly --> base
    language["${tr("한국어 학습 예문과 동작 시간 곡선","Korean prompt corpus and timing curves")}"] --> base
    base --> sensor["${tr("센서 보정과 검증","Sensor correction and validation")}"]
    sensor --> unified["unified.npz + JSON"]`,
    `flowchart TD
    base["base.npz"] --> explore["${tr("보정 계수 6개 × 훈련 배치 4개","6 gains × 4 training layouts")}"]
    explore --> select{"${tr("유일한 만점 후보","One perfect candidate")}"}
    select -->|${tr("예","Yes")}| validation["${tr("별도 배치 4개에서 전후 비교","Paired comparison on 4 validation layouts")}"]
    select -->|${tr("아니요","No")}| retain["${tr("기존 버전 유지","Retain base")}"]
    validation --> check{"${tr("4회 모두 성공하고 개선","All four pass with improvement")}"}
    check -->|${tr("아니요","No")}| retain
    check -->|${tr("예","Yes")}| write["unified.npz"]
    write --> test["${tr("가중치 동결 후 10회 시험","10 held-out tests with frozen weights")}"]`,
    `flowchart TD
    weights["unified.npz"] --> minimal["${tr("독립 실행 · 한국어 50문장","Isolated run · 50 Korean prompts")}"]
    weights --> friction["${tr("24개 과제 × 3배치","24 tasks × 3 layouts")}"]
    weights --> local["${tr("A0912 공간 변동 · 4조건","A0912 spatial test · 4 cells")}"]
    minimal --> done["${tr("조작 36 · 거부 12 · 탐색 2","36 completed · 12 refused · 2 unscored")}"]
    friction --> time["${tr("72회 완료 · 120초 이내 51회","72 completed · 51 within 120 s")}"]
    local --> result["${tr("로컬 240회 성공 · 비공식","240 local successes · unofficial")}"]`
  ]
  const item = pages[index]
  return charts[index].replace('\n','\n    accTitle: '+item.title+'\n    accDescr: '+item.desc+'\n')
}

async function render(browser,locale) {
  lang=locale
  pages=[]
  architecture()
  pipeline()
  adaptation()
  evaluation()
  fs.mkdirSync(lang,{recursive:true})
  const tab=await browser.newPage()
  await tab.setViewport({width:W,height:H})
  await tab.setContent('<!doctype html><html lang="'+lang+'"><head><title>p1 · '+tr('조립 시스템 도해','Assembly diagrams')+
    '</title><style>@page{size:1600px 900px;margin:0}body{margin:0}section{break-after:page}section:last-child{break-after:auto}svg{display:block}</style></head><body>'+
    pages.map(p=>'<section>'+p.svg.replaceAll('id="tip"','id="'+p.name+'"').replaceAll('url(#tip)','url(#'+p.name+')')+'</section>').join('')+'</body></html>')
  const layout=await tab.evaluate(async()=>{
    await document.fonts.ready
    const small=[]
    for(const el of document.querySelectorAll('text[data-limit]')){
      const size = +el.getAttribute('font-size')
      const adjusted = Math.min(size,Math.floor(size*el.dataset.limit/el.getComputedTextLength()))
      if(adjusted < 18) small.push([el.textContent,adjusted])
      el.setAttribute('font-size',adjusted)
      if(el.getComputedTextLength()>Number(el.dataset.limit)+1) throw new Error(el.textContent)
    }
    return small
  })
  assert.deepEqual(layout,[])
  const sections=await tab.$$('section')
  for(let i=0;i<pages.length;i++){
    const file=lang+'/'+pages[i].name
    await sections[i].screenshot({path:file+'.png'})
    const output = await sections[i].evaluate(el=>el.firstChild.outerHTML)
    fs.writeFileSync(file+'.svg',output+'\n')
  }
  await tab.pdf({path:'p1-'+lang+'.pdf',preferCSSPageSize:true,printBackground:true})
  await tab.close()
  const md = ['# p1 · '+tr('시스템 도해','System diagrams'),
    tr('[English](en.md) · [발표용 PDF](p1-ko.pdf) · [처음으로](../../README.md)',
       '[한국어](ko.md) · [Presentation PDF](p1-en.pdf) · [Home](../../README.en.md)')]
  const refs = [
    ['scripts/assemble.py','assembly/autonomous.py','assembly/unified_model.py','scripts/friction.py'],
    ['assembly/unified_train.py','runs/autonomy/unified.json','results/campaign/lerobot.json','results/campaign/lerobot_pair.json'],
    ['assembly/adapt.py','results/autonomy/adapt.json','results/autonomy/suite/report.json'],
    ['results/autonomy/independent.json','results/autonomy/friction.json','results/autonomy/dex/report.json','Benchmark/autodex/README.md']]
  for(let i=0;i<pages.length;i++) {
    const p=pages[i], base=lang+'/'+p.name
    md.push('## '+(i+1)+'. '+p.title,p.desc,'!['+p.title+']('+base+'.png)',
      '[SVG]('+base+'.svg) · '+refs[i].map(file=>'[`'+file+'`]('+(file.startsWith('runs/')?'https://huggingface.co/sel0000/p1/blob/main/':'../../')+file+')').join(' · '),
      '<details><summary>'+tr('수정 가능한 Mermaid 흐름도','Editable Mermaid flowchart')+'</summary>',
      '```mermaid\n'+mermaid(i)+'\n```','</details>')
  }
  md.push('## '+tr('그림 다시 만들기','Rebuilding the figures'),
    tr('모델 파일을 복원한 뒤 이 디렉터리에서 아래 명령을 실행합니다. Chromium과 Noto Sans KR 글꼴이 필요합니다.',
       'Restore the model first. Run these commands in this directory with Chromium and the Noto Sans KR font installed.'),
    '```bash\nnpm ci\nCHROME_BIN="$(command -v chromium)" node render.cjs\n```',
    tr('원본은 [render.cjs](render.cjs)에 있습니다. 정적 그림은 GitHub에서 바로 열 수 있습니다. Mermaid 11.12.2의 밝은 테마와 어두운 테마에서 흐름도를 검사합니다.',
       '[render.cjs](render.cjs) contains the figure source. The static figures work without Mermaid. The script checks the flowcharts in Mermaid 11.12.2 with light and dark themes.'))
  fs.writeFileSync(lang+'.md',md.join('\n\n')+'\n')
  for(const theme of ['default','dark']){
    const test=await browser.newPage()
    await test.setContent('<!doctype html><body></body>')
    await test.addScriptTag({path:require.resolve('mermaid/dist/mermaid.min.js')})
    await test.evaluate(async(theme,charts)=>{
      mermaid.initialize({startOnLoad:false,theme,securityLevel:'strict'})
      for(const [i,chart] of charts.entries()){
        const {svg}=await mermaid.render('chart'+i,chart)
        const doc=new DOMParser().parseFromString(svg,'image/svg+xml')
        for(const tag of ['title','desc']) if(!doc.querySelector(tag)?.textContent) throw Error(tag)
      }
    },theme,pages.map((_,i)=>mermaid(i)))
    await test.close()
  }
  console.log(lang,'4 diagrams, PDF, SVG and Mermaid verified')
}
async function main() {
  const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN,headless:true,
    args:process.env.CHROME_NO_SANDBOX==='1'?['--no-sandbox']:[]})
  try {for (const locale of ['ko','en']) await render(browser,locale)}
  finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
