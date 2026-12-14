// Rebuild the bilingual figures from the committed trial logs and model metadata.
// Run "npm ci" in this directory, then set CHROME_BIN and run "node render.cjs".
const fs = require('node:fs')
const assert = require('node:assert/strict')
const puppeteer = require('puppeteer-core')
process.chdir(__dirname)
const read = p => JSON.parse(fs.readFileSync('../../' + p, 'utf8'))
const log = p => read('results/autonomy/' + p + '.json')
const adapt = log('adapt'), suite = log('suite/report'), friction = log('friction')
const plates = require('./plates.cjs')
const samples = read('docs/diagrams/samples/evidence.json')
const release = read('release/multiple-loops.json')
const independent = log('independent')
const meta = release.files.find(r => r.path==='runs/autonomy/unified.npz')
assert.equal(meta.sha256,samples.model)
const scores = log('dex/report'), demos = samples.demonstrations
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
  box(56,37,234,50,ink,'none',11)
  text(173,72,'Multiple Loops',29,760,'#79F0CE',206,'middle')
  text(315,74,title,44,750,ink,935)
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
    plan --> score
    ik -.-> table
    plan -.-> cases`,
    `flowchart TD
    single["L0 · ${tr("단팔 시연 48개","48 single-arm demos")}"] --> t1["L1 · 10 Hz"]
    dual["L0 · ${tr("양팔 시연 96개","96 dual-arm demos")}"] --> pairFrames["L1 · 25 Hz"]
    t1 --> t2["L2 · ${tr("깊이와 관절 한계","Depth and joint limits")}"]
    pairFrames --> pairChecks["L2 · ${tr("시드와 첫 영상 중복 검사","Check for duplicate seeds and frames")}"]
    t2 --> table["L3 · LeRobot v3 · 4,272 × 7D"]
    pairChecks --> pair["L3 · LeRobot v3 · 43,104 × 14D"]
    table --> basis["${tr("공통 궤적 기저","Trajectory basis")}"]
    pair --> poly["${tr("팔별 다항 회귀","Per-arm regressors")}"]
    basis --> base["base.npz"]
    poly --> base
    language["${tr("한국어 학습 예문과 동작 시간 곡선","Korean prompt corpus and timing curves")}"] --> base
    base --> sensor["L4 · ${tr("센서 보정과 검증","Sensor correction and validation")}"]
    sensor --> unified["unified.npz + JSON"]
    unified --> test["${tr("가중치를 고정하고 과제 평가","Run tasks with frozen weights")}"]
    cases["${tr("참조 영상 26개에서 목표 수동 정의","Goals transcribed from 26 clips")}"] --> test`,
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
  const evidence={lang,samples,table,pair,suite,friction,adapt,fast}
  const desktop=plates(evidence), mobile=plates(evidence,true)
  pages=desktop.slides
  adaptation()
  evaluation()
  const sheets = pages.concat(mobile.slides,desktop.readme,mobile.readme)
  const paperSizes = pages.map(p=>'@page '+p.name+'{size:'+(p.width||W)+'px '+(p.height||H)+'px;margin:0}').join('')
  fs.mkdirSync(lang,{recursive:true})
  const tab=await browser.newPage()
  await tab.setViewport({width:W,height:H})
  await tab.setContent('<!doctype html><html lang="'+lang+'"><head><title>Multiple Loops · '+tr('조립 시스템 도해','Assembly diagrams')+
    '</title><style>'+paperSizes+'body{margin:0}section{width:max-content}svg{display:block}@media print{.screen-only{display:none}}</style></head><body>'+
    sheets.map((p,i)=>'<section '+(i<pages.length?'style="page:'+p.name+'"':'class="screen-only"')+'>'+p.svg.replaceAll('id="tip"','id="'+p.name+'"').replaceAll('url(#tip)','url(#'+p.name+')')+'</section>').join('')+'</body></html>')
  const layout=await tab.evaluate(async()=>{
    await document.fonts.ready
    const small=[]
    for (const img of document.querySelectorAll('svg image')) {
      const source = new Image()
      source.src = img.getAttribute('href')
      await source.decode()
    }
    for(const el of document.querySelectorAll('text[data-limit]')){
      const size = +el.getAttribute('font-size')
      const adjusted = Math.min(size,Math.floor(size*el.dataset.limit/el.getComputedTextLength()))
      if(adjusted < (el.closest('svg').hasAttribute('data-plate') ? 20 : 18)) small.push([el.textContent,adjusted])
      el.setAttribute('font-size',adjusted)
      if(el.getComputedTextLength()>Number(el.dataset.limit)+1) throw new Error(el.textContent)
    }
    for(const svg of document.querySelectorAll('svg[data-plate]')) {
      const outer=svg.getBoundingClientRect()
      const seen=[]
      for(const el of svg.querySelectorAll('text, image')) {
        const r=el.getBoundingClientRect()
        if(r.x<outer.x || r.y<outer.y || r.right>outer.right || r.bottom>outer.bottom) {
          throw Error('Outside figure: '+el.textContent)
        }
        for(const item of seen) {
          const u=item.bounds
          if(Math.min(u.right,r.right)-Math.max(u.x,r.x)>2 &&
             Math.min(u.bottom,r.bottom)-Math.max(u.y,r.y)>4)
            throw Error('Overlap: '+el.textContent+' / '+item.label)
        }
        seen.push({bounds:r,label:el.textContent||'frame'})
      }
    }
    return small
  })
  assert.deepEqual(layout,[])
  const sections=await tab.$$('section')
  for(let i=0;i<sheets.length;i++){
    const file=lang+'/'+sheets[i].name
    await sections[i].screenshot({path:file+'.png'})
    if(sheets[i].name.endsWith('-mobile')) continue
    const output = await sections[i].evaluate(el=>el.firstChild.outerHTML)
    fs.writeFileSync(file+'.svg',output+'\n')
  }
  await tab.pdf({path:'Multiple-Loops-'+lang+'.pdf',preferCSSPageSize:true,printBackground:true})
  await tab.close()
  const md = ['# Multiple Loops · '+tr('시스템 도해','System diagrams'),
    tr('[English](en.md) · [발표용 PDF](Multiple-Loops-ko.pdf) · [처음으로](../../README.md)',
       '[한국어](ko.md) · [Presentation PDF](Multiple-Loops-en.pdf) · [Home](../../README.en.md)')]
  const refs = [
    ['scripts/assemble.py','assembly/autonomous.py','assembly/unified_model.py','scripts/friction.py'],
    ['assembly/unified_train.py','runs/autonomy/unified.json','results/campaign/lerobot.json','results/campaign/lerobot_pair.json'],
    ['assembly/adapt.py','results/autonomy/adapt.json','results/autonomy/suite/report.json'],
    ['results/autonomy/independent.json','results/autonomy/friction.json','results/autonomy/dex/report.json','Benchmark/autodex/README.md']]
  const captions = [
    tr('상위 정책은 연속된 1~4개 문자를 특징으로 사용해 의도를 추정합니다. 단팔의 부품 분류기는 은닉 유닛 64개로 7종을 구분하고 깊이 관측과 대조합니다. 두 정책의 선택이 다르면 동작을 보류합니다. 부품 수만 지정한 경우 [목표 계획기](../../scripts/goal_assembly.py)가 매번 남은 순서를 다시 정합니다.',
       'The executive uses character n-grams of lengths 1 through 4 to estimate intent. A separate single-arm classifier with 64 hidden units distinguishes seven part types and checks them against depth observations. The arm stops on disagreement. The [goal planner](../../scripts/goal_assembly.py) replans after each placement for count-only goals.'),
    tr('맨 위의 영상은 단팔 패널 장착 시연 24번과 양팔 동시 삽입 시연 0번의 RGB 관측입니다. 점은 왼쪽부터 각 영상에 해당하는 시점입니다. J1은 첫 번째 관절의 실제 각도이며, 양팔은 1번 팔을 표시했습니다. 두 그래프의 축 범위가 다릅니다.',
       'The RGB frames come from single-arm solar panel episode 24 and paired insertion episode 0. Dots mark these frames in order. J1 is the measured first joint angle, using arm 1 for the pair. The two plots use different scales.')]
  for(let i=0;i<pages.length;i++) {
    const p=pages[i], base=lang+'/'+p.name
    const figure=i<2?'<a href="'+base+'.png"><picture><source media="(max-width: 740px)" srcset="'+base+'-mobile.png"><img width="100%" src="'+base+'.png" alt="'+p.title+'"></picture></a>':'!['+p.title+']('+base+'.png)'
    md.push('## '+(i+1)+'. '+p.title,p.desc,figure)
    if(i<2) md.push(captions[i])
    const hub='https://huggingface.co/'+release.repo_id+'/blob/'+release.revisions.model+'/'
    md.push('[SVG]('+base+'.svg) · '+refs[i].map(file=>'[`'+file+'`]('+(file.startsWith('runs/')?hub:'../../')+file+')').join(' · '),
      '<details><summary>'+tr('수정 가능한 Mermaid 흐름도','Editable Mermaid flowchart')+'</summary>',
      '```mermaid\n'+mermaid(i)+'\n```','</details>')
  }
  md.push('## '+tr('SPHEREx 설계 참고자료','SPHEREx design references'),
    tr('세 논문의 도식에서 입력과 출력, 병렬 처리, 보정과 검증의 배치를 참고했습니다. 아래의 [L0–L4 정의](../../architecture/learning_math.md#4-spherex에서-가져온-데이터-처리-원칙)는 이 프로젝트의 로봇 데이터에 맞춘 것입니다.',
       'Three SPHEREx figures informed the layout of inputs, outputs, parallel paths and calibration. The [L0–L4 definitions](../../architecture/learning_math.md#4-spherex에서-가져온-데이터-처리-원칙) below are specific to these robot demonstrations.'),
    ['- [The SPHEREx Sky Simulator · Fig. 1](https://arxiv.org/abs/2505.24856v1) — '+tr('관측 입력, 시뮬레이터 모듈, 산출물을 분리했습니다.','Separate inputs, simulation modules and outputs.'),
     '- [The SPHEREx Satellite Mission · Fig. 14](https://arxiv.org/abs/2511.02985v2) — '+tr('처리 단계마다 남는 자료를 표시했습니다.','Identify the products retained at each processing level.'),
     '- [The SPHEREx Image and Spectrophotometry Processing Pipeline · Fig. 1](https://arxiv.org/abs/2511.15823v2) — '+tr('병렬 입력과 보정 경로를 구분했습니다.','Distinguish parallel data sources and calibration paths.')].join('\n'),
    tr(['| 단계 | 산출물 | 확인 기준 |','|---|---|---|',
       '| L0 | 단팔 RGB-D와 양팔 RGB, 관절 상태, 행동 | 시연별 출처와 원본 보존 |',
       '| L1 | 10 Hz 단팔과 25 Hz 양팔 에피소드 | 시각, 프레임 순서, 에피소드 경계 |',
       '| L2 | 학습에 사용할 수 있는 관측과 행동 | 단팔 깊이와 관절 한계, 양팔 시드와 첫 영상의 중복, 배열 차원과 해시 |',
       '| L3 | 학습용 LeRobot v3 두 세트와 `base.npz` | 에피소드 단위로 학습 분할과 프레임 수 확인 |',
       '| L4 | 보정 검증 기록, `unified.npz`, 시행별 시험표 | 검증 배치에서 개선 후 가중치 고정, 별도 시험과 실패 원인 기록 |'],
      ['| Level | Output | Check |','|---|---|---|',
       '| L0 | Single-arm RGB-D, paired RGB, joint states and actions | Preserve each original and its source |',
       '| L1 | Episodes at 10 Hz and 25 Hz | Timestamps, frame order and episode boundaries |',
       '| L2 | Observations and actions ready for fitting | Depth and joint limits for the single arm, duplicate seeds and first frames for the pair, array shapes and hashes |',
       '| L3 | Two LeRobot v3 training sets and `base.npz` | Training split and frame counts by episode |',
       '| L4 | Calibration trials, `unified.npz` and test records | Require improvement on validation, freeze weights and log separate tests and failures |']).join('\n'),
    tr('학습 시연은 MuJoCo에서 생성했습니다. `task/` 참조 영상은 [과제 정의](../../assembly/transfer_cases.py)에 사용했습니다. 실행기는 미리 정의한 과제 이름과 목표 관계를 사용합니다. 동작 학습에는 참조 영상을 쓰지 않았습니다.',
       'MuJoCo generated the training demonstrations. We transcribed the `task/` reference clips into [task definitions](../../assembly/transfer_cases.py). The runtime uses known task names and goal relations. The clips did not train the motion policies.'),
    '## '+tr('그림 다시 만들기','Rebuilding the figures'),
    tr('저장소에 포함된 [관측 기록](samples/evidence.json), 검증 로그와 프레임으로 그림을 다시 그릴 수 있습니다. [plates.cjs](plates.cjs)가 처음 두 그림을 구성하고 [render.cjs](render.cjs)가 PNG, SVG, PDF와 Mermaid 문서를 만듭니다. Node.js, Chromium, Ubuntu Sans와 Noto Sans KR을 설치한 뒤 이 디렉터리에서 실행하세요.',
       'Rebuild from the included [observations](samples/evidence.json), frames and trial logs. [plates.cjs](plates.cjs) lays out the first two figures. [render.cjs](render.cjs) exports PNG, SVG, PDF and Mermaid. Run from this directory with Node.js, Chromium, Ubuntu Sans and Noto Sans KR.'),
    '```bash\nnpm ci\nCHROME_BIN="$(command -v chromium)" node render.cjs\n```',
    tr('관측값까지 새로 추출하려면 모델과 시연을 복원하고 저장소 루트에서 [학습 환경](../../README.md#학습-재현)으로 `python -m scripts.diagram_samples`를 실행한 뒤 다시 렌더링하세요. [추출 코드](../../scripts/diagram_samples.py)는 두 시연의 해시와 두 시뮬레이션의 성공 여부를 검사합니다. 과제 27과 38의 종료 장면은 [과제 갤러리](../tasks/ko.md)에서 가져옵니다.',
       'To refresh the observations, restore the model and demos and run `python -m scripts.diagram_samples` from the repository root in the [training environment](../../README.en.md#training), then render again. The [collector](../../scripts/diagram_samples.py) checks two expert episode hashes and two successful simulation runs. Final frames for tasks 27 and 38 come from the [task gallery](../tasks/en.md).'))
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
  console.log(lang,pages.length,'slides,',desktop.readme.length,'README figures,',
    mobile.slides.length+mobile.readme.length,'mobile layouts, PDF, SVG and Mermaid verified')
}
async function main() {
  const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN,headless:true,
    args:process.env.CHROME_NO_SANDBOX==='1'?['--no-sandbox']:[]})
  try {for (const locale of ['ko','en']) await render(browser,locale)}
  finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
