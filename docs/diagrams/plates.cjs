// Two layouts share the same labels, source frames, measurements and flow nodes.
// All assets are embedded so the SVGs can be opened independently of the repository.
const fs = require('node:fs')
const assert = require('node:assert/strict')
const {createHash} = require('node:crypto')

const navy='#101F33', white='#FFFFFF', ink='#132A40', slate='#425870', rule='#CCD8E1'
const mint='#79F0CE', paper='#F6F9FB'
const tracks = [
  {solid:'#026958', tint:'#E6F7F1', line:'#87C8B8'},
  {solid:'#434CA9', tint:'#EEEDFF', line:'#B1B7EC'},
  {solid:'#984012', tint:'#FFF1E5', line:'#F1B88C'}
]
const esc = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const sha = data => createHash('sha256').update(data).digest('hex')

function images(samples) {
  const sources={}
  function add(key, file, hash) {
    const data = fs.readFileSync(file)
    assert.equal(sha(data),hash,file)
    sources[key] = 'data:image/'+(file.endsWith('jpg')?'jpeg':'png')+';base64,'+data.toString('base64')
  }
  for(const [file,hash] of Object.entries(samples.images)) add(file,'samples/'+file,hash)
  for(const code of ['27','38']) {
    const dir='../tasks/'+code+'/'
    const row=JSON.parse(fs.readFileSync(dir+'trial.json'))
    assert.equal(row.result.model_sha256,samples.model)
    assert.ok(row.result.success && row.result.code===code && row.result.index===39205)
    add(code,dir+'end.jpg',row.sha256['end.jpg'])
  }
  return sources
}

module.exports = function plates({lang,samples,table,pair,suite,friction,adapt,fast}, narrow=false) {
  const t = (ko,en) => lang==='ko'?ko:en
  const photos=images(samples)
  const {table:single,pair:dual}=samples.observations
  for(const [ep,report] of [[single,table],[dual,pair]]) {
    assert.equal(ep.fps,report.fps)
    assert.equal(ep.joint_1_rad.length*report.episodes,report.frames_verified)
    assert.equal(ep.frames.at(-1),ep.joint_1_rad.length-1)
  }
  assert.deepEqual([single.episode,dual.episode,samples.intent_labels,samples.language_width,samples.part_classes],
    [24,0,34,64,7])
  assert.deepEqual([suite.counts.table.trials,suite.counts.pair.trials,suite.models.after],[70,10,samples.model])
  const head = []
  let svg='', id, width, height, serial
  const put = markup => { svg+=markup }
  const group = (x,y) => put('<g transform="translate('+x+' '+y+')">')
  const end = () => put('</g>')
  function rect(x,y,w,h,fill,stroke='none',r=0,line=2) {
    put('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+line+'"/>')
  }
  function line(d,c=rule,w=2,tips=false,dash=false) {
    put('<path d="'+d+'" stroke="'+c+'" stroke-width="'+w+'" fill="none" stroke-linecap="round" stroke-linejoin="round"'+
      (tips?' marker-end="url(#'+id+'-arrow)"':'')+(dash?' stroke-dasharray="8 8"':'')+'/>')
  }
  const flow = (d,dash=false) => line(d,ink,3.3,true,dash)
  function circle(x,y,r,col) {put('<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+col+'"/>')}
  function text(x,y,str,size,max,color=ink,weight=600,anchor='start',mono=false) {
    put('<text x="'+x+'" y="'+y+'" font-size="'+size+'" data-limit="'+max+'" fill="'+color+'" font-weight="'+weight+
      '" text-anchor="'+anchor+'"'+(mono?' font-family="Ubuntu Sans Mono,DejaVu Sans Mono,monospace"':'')+'>'+esc(str)+'</text>')
  }
  const mid=(x,y,str,sz,max,c,w,m=false)=>text(x,y,str,sz,max,c,w,'middle',m)
  const right=(x,y,str,sz,max,c,w,m=false)=>text(x,y,str,sz,max,c,w,'end',m)
  function photo(key,x,y,w,h,r=0) {
    assert.ok(photos[key],key)
    const clip=id+'-photo-'+serial++
    put('<clipPath id="'+clip+'">')
    rect(x,y,w,h,white,'none',r)
    put('</clipPath><image x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+
      '" preserveAspectRatio="xMidYMid slice" href="'+photos[key]+'" clip-path="url(#'+clip+')"/>')
  }
  // Icons use a local 40 × 40 coordinate system.
  function icon(type,x,y,c) {
    const paths={
      message:'M4 4 H36 V29 H18 L9 36 V29 H4 Z M11 13 H29 M11 20 H23',
      layers:'M2 11 L20 2 L38 11 L20 20 Z M2 19 L20 28 L38 19 M2 27 L20 36 L38 27',
      eye:'M2 20 Q20 -6 38 20 Q20 46 2 20 Z M26 20 A6 6 0 1 1 14 20 A6 6 0 1 1 26 20',
      lens:'M3 9 H12 L16 4 H24 L28 9 H37 V33 H3 Z M28 21 A8 8 0 1 1 12 21 A8 8 0 1 1 28 21',
      aim:'M3 14 V3 H14 M26 3 H37 V14 M37 26 V37 H26 M14 37 H3 V26 M13 20 H27 M20 13 V27',
      check:'M37 20 A17 17 0 1 1 3 20 A17 17 0 1 1 37 20 M11 20 L17 26 L29 13',
      file:'M6 3 H24 L34 13 V37 H6 Z M24 3 V13 H34 M13 21 H27 M13 29 H24',
      database:'M3 9 a17 6 0 1 0 34 0 a17 6 0 1 0 -34 0 V31 a17 6 0 0 0 34 0 V9 M3 20 a17 6 0 0 0 34 0',
      route:'M20 2 V13 M5 27 V19 H35 V27 M20 13 V27 M1 27 H9 V35 H1 Z M16 27 H24 V35 H16 Z M31 27 H39 V35 H31 Z'
    }
    group(x,y); line(paths[type],c,3); end()
  }
  function start(name, title,desc,w,h,subtitle) {
    id=name+(narrow?'-mobile':'')
    width=w; height=h; serial=0
    head.push({name:id,title,desc,width,height})
    svg='<svg xmlns="http://www.w3.org/2000/svg" lang="'+lang+'" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+
      '" role="img" data-plate="1" aria-labelledby="'+id+'-title '+id+'-desc" font-family="Ubuntu Sans,Noto Sans KR,Arial,sans-serif">'+
      '<title id="'+id+'-title">'+esc(title)+'</title><desc id="'+id+'-desc">'+esc(desc)+'</desc>'+
      '<defs><marker id="'+id+'-arrow" viewBox="0 0 16 16" refX="14" refY="8" markerWidth="16" markerHeight="16" markerUnits="userSpaceOnUse" orient="auto">'+
      '<path fill="'+ink+'" d="M0 0 L16 8 L0 16 L4 8 Z"/></marker></defs>'
    rect(0,0,w,h,white)
    const top=narrow?88:108
    rect(0,0,w,top,navy)
    if (narrow) {
      text(18,39,'Multiple',22,91,mint,760)
      text(18,63,'Loops',22,91,mint,760)
    } else {
      text(38,66,'Multiple Loops',34,243,mint,760)
    }
    const left=narrow?124:310
    line('M'+left+' 23 V'+(top-23),'#496178')
    text(left+(narrow?20:36),narrow?56:70,title,narrow?35:46,w-left-(narrow?40:684),white,760)
    if(!narrow) right(w-40,65,subtitle,26,590,mint,650)
  }
  function finish(){
    rect(1,1,width-2,height-2,'none','#20334C',0,2)
    head.at(-1).svg=svg+'</svg>'
  }

  function controller(index,x,y) {
    const {solid,tint,line:edge}=tracks[index]
    const data = [
      {
        title:t('단팔 조립','Single-arm assembly'), rate:'10 Hz',
        input:t('상단 RGB-D · 부품과 목표 위치','Overhead RGB-D · part and goal'),
        branches:[[t('상위 정책','Executive'),t('행동 선택','Pick an action')],
          [t('부품 분류 MLP','Part MLP'),t('7종 중 선택','1 of 7 parts')]],
        action:t('대상 일치 시 궤적 계산','Move on agreement'),
        detail:t('89시점 경로 · 역기구학','89 poses · inverse kinematics'),
        loop:t('배치 후 다시 관측','Observe after placement'),
        images:samples.runs.table.frames.map(i=>'run-table-'+i+'.png'),
        score:suite.counts.table, label:t('단일 작업 완료','Single tasks completed'),
        note:t('7개 작업 × 10개 배치','7 skills × 10 layouts')
      },
      {
        title:t('양팔 동시 삽입','Paired insertion'), rate:'25 Hz',
        input:t('첫 RGB 영상 · 두 팔의 관절 상태','First RGB frame and joint states'),
        branches:[[t('팔 1 · 빨강','Arm 1 · red'),t('다항 회귀','Polynomial fit')],
          [t('팔 2 · 파랑','Arm 2 · blue'),t('다항 회귀','Polynomial fit')]],
        action:t('두 팔의 명령 동기화','Synchronize both arms'),
        detail:t('449시점 × 14차원 행동','449 steps × 14D actions'),
        loop:t('개루프 실행 후 안착 확인','Open loop, then check seating'),
        images:samples.runs.pair.frames.map(i=>'run-pair-'+i+'.png'),
        score:suite.counts.pair,label:t('동시 삽입 완료','Insertions completed'),
        note:t('두 블록을 각각의 소켓에 삽입','Two blocks in matching sockets')
      },
      {
        title:t('큐브와 버튼','Cubes and buttons'), rate:'task/',
        input:t('현재 장면과 목표 패턴 비교','Compare scene and target'),
        branches:[[t('큐브','Cubes'),t('지지 관계','Support order')],[t('버튼','Buttons'),t('색상 패턴','Color pattern')]],
        action:t('기하 계획으로 순서 결정','Plan the move order'),
        detail:t('마찰 파지 또는 버튼 누르기','Friction grasp or button press'),
        loop:t('결과 관측 · 필요 시 재파지','Check result, regrasp cubes if needed'),
        images:['27','38'],score:{passed:friction.passed,trials:friction.total},
        label:t('채점 과제 완료','Scored trials completed'),
        note:t('24개 과제 × 3개 배치','24 tasks × 3 layouts')
      }
    ][index]
    group(x,y)
    rect(0,0,480,794,tint,edge,14)
    rect(0,0,480,68,solid,'none',13)
    rect(0,38,480,30,solid)
    rect(16,13,42,42,white,'none',7)
    mid(37,43,'ABC'[index],27,36,solid,820,true)
    text(74,45,data.title,31,282,white,750)
    right(458,43,data.rate,24,94,white,650,true)
    icon(['eye','lens','aim'][index],34,94,solid)
    text(90,124,data.input,25,365,ink,620)
    // The two inputs in C are alternative task types. Only A and B combine results.
    for(const [i,[header,sub]] of data.branches.entries()) {
      const dx=i?344:136
      flow('M240 147 V157 H'+dx+' V183')
      rect(dx-96,186,192,97,white,edge,9)
      mid(dx,226,header,27,178,solid,780)
      mid(dx,261,sub,24,178,ink,540)
      if(index===2) flow('M'+dx+' 284 V321')
      else line('M'+dx+' 284 V301 H240',ink,3.3)
    }
    circle(240,157,4.8,ink)
    if(index!==2) {circle(240,301,4.8,ink);flow('M240 301 V321')}
    rect(40,324,400,100,white,solid,10,3)
    mid(240,365,data.action,28,370,solid,780)
    mid(240,402,data.detail,25,375,ink,550)
    if(index!==1) {
      flow('M40 374 H19 V113 H29',true)
      line('M19 374 V461 H46',ink,3.3,false,true)
      circle(19,374,4.5,ink)
      text(55,469,data.loop,23,410,solid,650)
    } else {
      line('M240 424 V438',ink,3)
      mid(240,469,data.loop,23,450,solid,680)
    }
    for(const [i,key] of data.images.entries()) photo(key,12+i*231,492,225,162,7)
    // The score covers the full suite for that path, not just the pictured run.
    rect(18,681,6,82,solid,'none',2)
    const a=data.score
    text(40,723,a.passed+'/'+a.trials,43,155,solid,800,true)
    text(212,719,data.label,24,257,ink,690)
    text(40,761,data.note,23,420,slate,560)
    end()
  }
  function architecture() {
    start('architecture',t('모델 아키텍처','Model architecture'),
      t('한국어 지시에 따라 세 제어 경로 중 하나를 선택합니다. 단팔 조립과 큐브 조작은 결과를 다시 관측하고, 양팔 동시 삽입은 첫 관측으로 동작을 결정합니다.',
        'Multiple Loops routes Korean commands to three controllers. Single-arm assembly and cube handling use feedback. Paired insertion uses only the initial observation.'),
      narrow?552:1560,narrow?2800:1220,'Doosan A0912  ×  Robotiq 2F-85    /    MuJoCo 4.1.0')
    const left=t('한국어 지시','Korean command'), weight=t('고정 가중치','Frozen weights')
    const route=t('작업 선택','Task selection'), detail=t('문법 검사 · 34개 의도 분류','Goal grammar · 34 intent classes')
    if(!narrow) {
      for(const [i,[a,b,ic]] of [[left,t('작업 순서 또는 부품 수','Steps or number of parts'),'message'],
        [route,detail,'route'],[weight,'unified.npz  +  JSON','layers']].entries()){
        group([36,540,1090][i],142)
        const dark=i===1, w=dark?480:434
        rect(0,0,w,110,dark?navy:paper,dark?navy:rule,12)
        icon(ic,24,35,dark?mint:slate)
        text(86,44,a,30,w-98,dark?white:ink,750)
        text(86,83,b,24,w-98,dark?mint:slate,540,'start',i===2)
        end()
      }
      flow('M471 197 H534')
      flow('M1089 197 H1026')
      line('M780 253 V281',ink,3.3)
      for(const x of [276,780,1284]) flow('M780 281 H'+x+' V312')
      circle(780,281,6,ink)
      for(let i=0;i<3;i++) controller(i,36+504*i,316)
      line('M36 1166 H103',ink,3.3,true,true)
      text(120,1174,t('재관측','Feedback'),24,182,slate)
      text(331,1174,t('해석이 불확실하거나 단팔 정책의 선택이 다르면 동작을 보류합니다.',
        'Uncertain instructions or conflicting single-arm decisions halt execution.'),24,1036,ink,590)
      right(1524,1174,'01 / 04',24,135,slate,650,true)
    } else {
      icon('message',22,109,ink)
      text(73,138,left,25,213)
      icon('layers',311,109,ink)
      text(364,138,weight,24,172)
      flow('M157 158 V180');flow('M397 158 V180')
      rect(36,184,480,108,navy,'none',12)
      mid(276,228,route,31,430,white,750)
      mid(276,266,detail,25,440,mint,550)
      line('M36 237 H15 V1990',ink,3.3)
      for(let i=0;i<3;i++) {
        const y=324+i*816
        flow('M15 '+(y+34)+' H32')
        controller(i,36,y)
      }
      mid(276,2783,'MuJoCo 4.1.0   /   A0912  ×  2F-85',23,500,slate,600,true)
    }
    finish()
  }

  const levels=t(['전문가 시연','시간 정렬','품질 검사','정책 학습','검증과 평가'],
                 ['Expert demos','Time alignment','Data checks','Policy training','Validation'])
  function stage(n,top) {
    rect(36,top,68,46,navy,'none',7)
    mid(70,top+33,'L'+n,28,61,mint,740,true)
    text(36,top+87,levels[n],26,185,ink,710)
  }
  function signal(ep,lo,hi,color) {
    // The x axis uses the sample clock of this particular demonstration, including frame 0.
    const a=ep.joint_1_rad, last=a.length-1
    assert.ok(a.every(v=>Number.isFinite(v) && v>=lo && v<=hi))
    group(6,274)
    const left=78, w=504, h=74
    for(const [v,y] of [[hi,0],[lo,h]]) {
      right(left-12,y+7,v.toFixed(1),21,68,slate,540,true)
      line('M'+left+' '+y+' h'+w,rule,1.8)
    }
    const xy = i => [(left+w*i/last).toFixed(2), (h*(hi-a[i])/(hi-lo)).toFixed(2)]
    for(const i of [0,last/2,last]) {
      const x=left+w*i/last
      line('M'+x+' 0 v'+h,rule,1.6)
      mid(x,h+29,Number((i/ep.fps).toFixed(2))+' s',21,92,slate,570,true)
    }
    line('M'+a.map((_,i)=>xy(i).join(' ')).join(' L'),color,4.5)
    for(const i of ep.frames) {
      const [x,y]=xy(i)
      circle(x,y,7.2,white); circle(x,y,5.4,color)
    }
    end()
  }
  function source(index,x,y) {
    const dualArm=index===1, ep=dualArm?dual:single
    const key=dualArm?'pair':'table', stats=dualArm?pair:table
    const {solid,tint,line:edge}=tracks[index]
    const title=dualArm?t('양팔 · 동시 삽입','Pair · simultaneous insertion'):t('단팔 · 태양광 패널','Single arm · solar panel')
    const inputs=dualArm?t('전방 RGB · 양팔 관절 상태','Head RGB · both joint states'):t('상단 RGB-D · 관절 상태','Overhead RGB-D · joint state')
    const checks=dualArm?t('초기 영상과 시드 중복 검사','Check for duplicate first frames and seeds'):t('카메라 해상도 · 깊이 · 관절 한계','Resolution, depth and joint limits')
    const regression=dualArm?t('팔별 다항 회귀','Per-arm polynomial fit'):t('공통 궤적 기저 회귀','Shared trajectory basis')
    const steps=ep.joint_1_rad.length
    group(x,y)
    rect(0,0,632,225,tint,'none',12)
    rect(0,0,632,57,solid,'none',12)
    rect(0,30,632,30,solid)
    text(20,40,title,28,464,white,750)
    right(612,39,'EP '+String(ep.episode).padStart(2,'0'),24,112,white,690,true)
    ep.frames.forEach((i,n)=>photo(key+'-'+i+'.png',10+n*154,69,150,114,5))
    text(15,213,inputs,23,390,solid,620)
    right(614,213,steps+t('프레임',' frames')+'  ·  '+ep.fps+' Hz',22,222,solid,720)
    const j1 = dualArm?t('첫째 팔 J1','Arm 1 · J1'):t('단팔 J1','Single arm · J1')
    text(14,253,(narrow?'L1   ':'')+j1+'  (rad)',21,377,slate,600)
    right(615,253,t('●  위 영상의 시점','●  Frames shown above'),21,260,solid,600)
    signal(ep,dualArm?-0.7:-0.3,dualArm?-0.3:0.2,solid)
    flow('M316 388 V412')
    rect(0,416,632,77,white,edge,9)
    icon('check',18,434,solid)
    text(76,448,(narrow?'L2   ':'')+checks,25,539,ink,670)
    text(76,479,t('차원 · 유한값 · SHA-256 확인','Dimensions, finite values and SHA-256'),22,536,slate,520)
    flow('M316 494 V519')
    rect(0,523,632,143,tint,edge,10)
    icon('database',18,546,solid)
    text(76,559,(narrow?'L3   ':'')+'LeRobot v3   /   train',25,380,solid,750)
    right(612,558,dualArm?t('행동 14차원','14D actions'):t('행동 7차원','7D actions'),24,153,solid,650)
    text(76,596,stats.episodes+' × '+steps+'  =  '+stats.frames_verified.toLocaleString('en-US')+t('프레임',' frames'),29,524,ink,740)
    line('M20 612 H612',edge,1.6)
    mid(316,649,regression,26,600,solid,720)
    end()
  }
  function pipeline() {
    const count=table.episodes+pair.episodes, nFrames=(table.frames_verified+pair.frames_verified).toLocaleString('en-US')
    const totals=t('시연 '+count+'개   /   '+nFrames+'프레임',count+' demonstrations   /   '+nFrames+' frames')
    const detail=t('단팔과 양팔의 시연을 서로 다른 주기로 기록해 각각 학습합니다. 센서 보정을 검증하고 가중치를 고정한 뒤 정해진 배치에서 평가합니다.',
      'Each rig retains its own sampling rate. The system combines the fitted policies, validates a sensor correction and freezes the weights for evaluation.')
    start('pipeline',t('데이터 파이프라인','Data pipeline'),detail,narrow?680:1560,narrow?2330:1380,totals)
    const from={ko:'한국어 예문 · 시간 곡선', en:'Korean prompts · timing curves'}[lang]
    const total=t('보정 전 정책','Base policy')
    const gain=t('센서 파지 오차 보정','Sensor grasp correction')
    const frozen=t('가중치 고정','Freeze weights')
    const passed=adapt.after.filter(r=>r.success).length
    assert.ok(adapt.promoted && passed===4 && adapt.gain===1 && adapt.after.length===4)
    const validation=t('계수 1.0 · 검증 '+passed+'/4 통과','Gain 1.0 · '+passed+'/4 validations passed')
    const archive=t('26개 참조 영상 → 과제 수동 정의','26 reference clips → manual task definitions')
    const trials=t('24종 × 3개 배치 · 탐색 2종 제외','24 tasks × 3 layouts · 2 unscored tasks excluded')
    const clock=t('120초 이내 완료','Finished within 120 s')
    const complete=t('시간 제한 없이 완료','No time limit')
    function score(x,y,w,n,label) {
      const value=n+' / '+friction.total
      group(x,y)
      text(0,24,label,23,w-150,white,610)
      right(w,24,value,26,145,mint,730,true)
      rect(0,43,w,14,'#465971','none',3)
      rect(0,43,w*n/friction.total,14,mint,'none',3)
      end()
    }
    const base=(x,y)=>{
      rect(x,y,311,105,paper,rule,10)
      mid(x+155,y+39,total,24,295,slate,580)
      mid(x+155,y+80,'base.npz',30,295,ink,730,true)
    }
    const validate=(x,y)=>{
      rect(x,y,420,105,tracks[2].tint,tracks[2].line,10)
      mid(x+210,y+42,gain,27,390,tracks[2].solid,740)
      mid(x+210,y+80,validation,23,400,ink,600)
    }
    const checkpoint=(x,y)=>{
      rect(x,y,376,105,navy,'none',10)
      icon('file',x+23,y+33,mint)
      text(x+81,y+42,frozen,24,276,mint,650)
      text(x+81,y+81,'unified.npz',30,282,white,720,'start',true)
    }
    if(!narrow) {
      stage(0,148);stage(1,392);stage(2,545);stage(3,692);stage(4,1023)
      for(const y of [369,534,653,985])line('M36 '+y+' H209')
      text(36,278,t('MuJoCo 시뮬레이션','MuJoCo simulation'),22,183,slate,540)
      text(36,314,t('역기구학 시연','Scripted IK'),22,184,slate,540)
      text(36,513,t('관절각과 시간','Angle vs. time'),22,182,slate,540)
      text(36,819,t('에피소드 단위','Whole episodes'),22,185,slate,540)
      text(36,853,t('학습 분할만 사용','Train split only'),22,184,slate,540)
      source(0,236,138);source(1,892,138)
      line('M552 805 V831 H1208 V805',ink,3.3)
      circle(880,831,5.5,ink)
      flow('M880 831 V848')
      rect(236,858,436,90,paper,rule,9)
      mid(454,895,from,25,412,ink,710)
      mid(454,930,t('의도와 부품 선택 · 큐브 이송','Intent, part selection and cube timing'),22,410,slate,540)
      flow('M673 903 H711')
      base(715,851)
      line('M870 957 V975 H446 V997',ink,3.3)
      flow('M446 997 V1014')
      // Calibration is a separate validation step. No test log feeds the fit.
      line('M1059 850 V955',rule)
      text(1090,885,'SHA-256',24,415,slate,700,'start',true)
      text(1090,924,t('시연별 해시와 모델 이력 보존','Retain hashes and model lineage'),24,432,ink,600)
      validate(236,1018)
      flow('M657 1070 H713')
      checkpoint(718,1018)
      flow('M1095 1070 H1148')
      rect(1152,1018,372,105,white,rule,10)
      mid(1338,1060,t('고정한 배치에서 시험','Preset test layouts'),26,351,ink,730)
      mid(1338,1099,t('시행별 결과와 실패 사유','Trial outcomes and failures'),23,348,slate,550)
      flow('M1338 1123 V1156')
      rect(36,1160,1488,146,navy,'none',12)
      text(62,1204,t('평가 전용  /  task','Evaluation only  /  task'),24,552,mint,730)
      text(62,1245,archive,24,547,white,650)
      text(62,1281,trials,22,550,'#D2E2F0',550)
      line('M632 1184 V1282','#597085')
      score(674,1203,378,friction.passed,complete)
      score(1106,1203,380,fast,clock)
      text(36,1354,t('L0–L4는 SPHEREx의 처리 단계를 이 프로젝트의 로봇 데이터에 맞게 정의한 것입니다.',
        'L0–L4 adapt the SPHEREx processing levels to the robot demonstrations.'),23,1320,slate,560)
      right(1524,1354,'02 / 04',24,135,slate,650,true)
    } else {
      mid(340,130,totals,29,635,ink,680)
      mid(340,171,t('L0   /   MuJoCo 전문가 시연','L0   /   MuJoCo demonstrations'),24,630,slate,630)
      source(0,24,197);source(1,24,896)
      // The two training streams join only after their separate fits.
      line('M24 801 H9 V1576 H338 M24 1499 H9',ink,3)
      circle(9,1499,4,ink)
      flow('M338 1576 V1597')
      base(182,1601)
      text(19,1646,t('한국어 예문','Korean text'),22,134,slate,650)
      text(19,1678,t('시간 곡선','Timing'),22,135,slate,650)
      flow('M140 1654 H178')
      flow('M338 1707 V1733')
      validate(128,1737)
      text(20,1797,'L4',32,92,ink,750,'start',true)
      flow('M338 1843 V1869')
      checkpoint(150,1873)
      flow('M338 1979 V2004')
      rect(24,2008,632,284,navy,'none',12)
      mid(340,2052,t('평가 전용  /  task','Evaluation only  /  task'),29,591,mint,740)
      mid(340,2095,archive,28,596,white,650)
      mid(340,2134,trials,25,588,white,550)
      score(50,2153,580,friction.passed,complete)
      score(50,2220,580,fast,clock)
      mid(340,2320,'SPHEREx  /  L0–L4',22,540,slate,640,true)
    }
    finish()
  }
  architecture()
  pipeline()
  // The README also shows a proposed design and the earlier experiments.
  // Keep these separate from the four slides reporting the current system.
  const slideCount = head.length
  require('./feedback.cjs')({
    t,narrow,start,finish,group,end,rect,line,circle,text,mid,icon,
    navy,white,ink,slate,rule,mint,paper,tracks
  })
  return {slides:head.slice(0,slideCount),readme:head.slice(slideCount)}
}
