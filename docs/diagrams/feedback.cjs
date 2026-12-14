// Supplementary README diagrams. These are a design sketch and a map of
// earlier experiments, not additional steps in the released controller.
module.exports = function feedback({
  t,narrow,start,finish,group,end,rect,line,circle,text,mid,icon,
  navy,white,ink,slate,rule,mint,paper,tracks
}) {
  const [memory,human,plan]=tracks
  const wire=(path,color=ink)=>line(path,color,4)
  // The last segment is always horizontal or vertical. Match the arrowhead
  // to its path, including on the two long returns in the portrait layout.
  function arrow(path,x,y,dir='down',color=ink) {
    wire(path,color)
    const [a,b]=({up:[0,-1],down:[0,1],left:[-1,0],right:[1,0]})[dir]
    line(`M${x-13*a-9*b} ${y-13*b+9*a} L${x} ${y} L${x-13*a+9*b} ${y-13*b-9*a}`,color,5)
  }
  const down=(x,y,dy,c)=>arrow(`M${x} ${y} v${dy}`,x,y+dy,'down',c)
  const across=(x,y,dx,c)=>arrow(`M${x} ${y} h${dx}`,x+dx,y,dx>0?'right':'left',c)

  // Symbols and the two example poses use the same local coordinate system
  // in the landscape and portrait compositions.
  function glyph(name,x,y,c=ink) {
    const shapes={
      cube:'M20 1 L37 10 V30 L20 39 L3 30 V10 Z M3 10 L20 20 L37 10 M20 20 V39 M11 6 L28 15',
      grip:'M13 2 H27 V12 H13 Z M20 12 V17 M3 25 V17 H37 V25 M3 25 V35 H9 M37 25 V35 H31 M15 27 H25 V37 H15 Z',
      human:'M27 9 A7 7 0 1 1 13 9 A7 7 0 1 1 27 9 M5 37 V31 Q5 21 20 21 Q35 21 35 31 V37',
      verify:'M2 11 V2 H11 M29 2 H38 V11 M38 29 V38 H29 M11 38 H2 V29 M10 20 L17 27 L30 13',
      tag:'M3 3 H37 V37 H3 Z M11 11 H17 V17 H11 Z M26 11 H29 V19 H23 M11 24 V29 H17 M24 25 H29 V29 H24 Z'
    }
    if(!shapes[name]) return icon(name,x-20,y-20,c)
    group(x-20,y-20)
    line(shapes[name],c,3)
    end()
  }
  function arm(x,y,color,accent) {
    group(x-67,y-45)
    // A rotary arm and an open parallel gripper above a part.
    line('M28 77 L12 37 L65 10 L112 30 V42',color,14)
    for(const [cx,cy] of [[28,74],[12,37],[65,10],[112,30]]) {
      circle(cx,cy,10,color)
      circle(cx,cy,4,accent)
    }
    line('M7 87 H50 M15 81 H42 M96 63 V46 H128 V63',color,6)
    rect(102,65,20,20,accent,'none',2)
    line('M90 87 H134',color,4)
    end()
  }
  function position(x,y,success) {
    const c=(success?memory:plan).solid
    group(x-80,y-31)
    line('M37 32 H58 V57 H102 V32 H123 V65 H37 Z',c,4)
    if(success) {
      rect(66,16,28,34,c,'none',3)
      line('M60 20 V4 H100 V20',c,4)
      line('M129 10 l8 8 16 -16',c,5)
    } else {
      rect(20,0,28,24,c,'none',3)
      line('M57 11 H80 V40',c,3,false,true)
      line('M73 32 L80 41 L87 32',c,4)
      line('M128 6 l14 14 M142 6 l-14 14',c,4)
    }
    end()
  }
  function label(x,y,w,value,c) {
    rect(x-w/2,y-23,w,46,c.tint,'none',23)
    mid(x,y+9,value,26,w-16,c.solid,760)
  }
  function heading(x,y,w,n,title,c) {
    circle(x+24,y,23,c.solid)
    mid(x+24,y+9,n,25,38,white,780,true)
    text(x+63,y+11,title,32,w-65,c.solid,760)
  }
  const roles=[
    ['eye',t('언어와 상황 이해','Interpret context')],
    ['route',t('작업 분해와 계획','Plan subtasks')],
    ['cube',t('공간 추론과 행동 선택','Spatial reasoning')],
    ['grip',t('정밀 조작','Fine manipulation')]
  ]
  const command=t('자연어 명령','User command')
  const armName=t('단팔 또는 양팔 실행','One or two arms')
  const check=t('카메라로 성공 여부 확인','Check the result visually')
  const policy=t('통합 행동 정책','Shared policy')
  const loopNames=[t('다시 계획','Replan'),t('경험 재사용','Reuse a skill'),t('사람 개입','Human input')]
  const feedbackLabels=[t('실패','Failure'),t('성공','Success')]
  const returns=[
    [t('실패한 단계를 찾아','Find the failed step'),t('작업 순서를 수정','and revise the plan')],
    ['Experience Memory',t('성공한 절차를 저장','Save the procedure')]
  ]
  function outcomes(x,y,i,w,h) {
    const c=i===0?plan:memory
    rect(x,y,w,h,c.tint,c.line,18)
    heading(x+24,y+48,w-48,'0'+(i+1),loopNames[i],c)
    position(x+w/2,y+h/2-8,i===1)
    mid(x+w/2,y+h-69,returns[i][0],28,w-34,ink,700)
    mid(x+w/2,y+h-30,returns[i][1],26,w-30,slate,570)
  }
  function operator(x,y,w,h) {
    rect(x,y,w,h,human.tint,human.line,18)
    heading(x+20,y+48,w-40,'03',loopNames[2],human)
    glyph('human',x+w/2-48,y+112,human.solid)
    text(x+w/2-12,y+123,'UMI',31,95,ink,750)
    down(x+w/2,y+154,h-237,human.solid)
    mid(x+w/2,y+h-34,'Live Imitation',30,w-24,human.solid,760)
  }
  function pocket(x,y,w,h) {
    rect(x,y,w,h,navy,'none',18)
    mid(x+w/2,y+53,policy,27,w-25,mint,660)
    group(x+w/2-78,y+h/2-7)
    // A point set, a motion path and a target.
    for(const [x,y] of [[0,-14],[8,9],[13,-30],[23,-8],[27,22],[32,-26],[44,6],[51,-14],[52,29],[65,12]])
      circle(x,y,4,mint)
    line('M28 7 C70 -58 92 45 146 -14',white,4)
    circle(146,-14,13,mint)
    circle(146,-14,6,navy)
    end()
    mid(x+w/2,y+h-37,'PocketDP3',36,w-20,white,780)
  }
  function concept() {
    start('feedback-loops',narrow?t('피드백 설계 구상','Proposed loops'):t('세 가지 피드백 루프','Three feedback loops'),
      t('설계 구상입니다. 실패하면 작업을 다시 계획하고 성공하면 절차를 저장해 재사용합니다. 사람의 시범은 행동 정책을 갱신합니다.',
        'Proposed design. Failure triggers replanning. Successful skills inform future plans. Human corrections update the action policy.'),
      narrow?640:1560,narrow?1545:1010,t('설계 구상  /  VLA의 네 가지 역할','Proposed design  /  Four VLA roles'))
    if(!narrow) {
      const y=153
      rect(36,y,211,164,paper,rule,16)
      glyph('message',142,y+48)
      mid(142,y+118,command,29,188,ink,730)
      across(250,235,34)
      for(const [i,[ic,s]] of roles.entries()){
        const x=290+319*i
        rect(x,y,277,164,i===1?navy:paper,i===1?navy:rule,16)
        glyph(ic,x+66,y+48,i===1?mint:slate)
        text(x+104,y+58,'VLA '+(i+1),30,152,i===1?mint:slate,760,'start',true)
        mid(x+138.5,y+119,s,31,251,i===1?white:ink,760)
        if(i<3) across(x+280,235,33)
      }
      // Both feedback routes terminate at the planning role, independently.
      arrow('M224 440 V411 Q224 391 244 391 H660 Q680 391 680 371 V324',680,324,'up',plan.solid)
      arrow('M720 440 V411 Q720 391 740 391 H783 Q803 391 803 371 V324',803,324,'up',memory.solid)
      down(1386,319,114)
      outcomes(36,440,0,376,274)
      outcomes(454,440,1,392,274)
      operator(888,440,317,274)
      pocket(1250,440,274,274)
      across(1208,663,35,human.solid)
      down(1386,716,112)
      for(const [i,x] of [224,650].entries()){
        const c=i===0?plan:memory
        arrow(`M${x} 833 V721`,x,721,'up',c.solid)
        label(x+95,774,135,feedbackLabels[i],c)
      }
      rect(888,835,636,139,paper,rule,16)
      arm(1005,902,ink,memory.solid)
      text(1118,917,armName,36,380,ink,750)
      across(885,905,-33)
      rect(36,835,810,139,navy,'none',16)
      glyph('verify',183,905,mint)
      text(239,917,check,36,570,white,730)
    } else {
      glyph('message',173,154)
      text(215,165,t('사람의 자연어 명령','Human instruction'),32,370,ink,710)
      down(320,194,36)
      rect(70,236,500,344,paper,rule,16)
      for(const [i,[ic,s]] of roles.entries()){
        const y=279+86*i
        if(i===1) rect(70,y-43,500,86,navy)
        if(i===3) line(`M92 ${y-43} H548`,rule)
        glyph(ic,114,y,i===1?mint:slate)
        text(155,y+10,'VLA '+(i+1),28,98,i===1?mint:slate,750,'start',true)
        text(274,y+10,s,29,279,i===1?white:ink,710)
      }
      down(196,582,44)
      pocket(70,632,198,263)
      operator(310,632,260,263)
      across(308,844,-34,human.solid)
      down(196,897,40)
      rect(70,943,500,92,paper,rule,14)
      glyph('grip',125,989)
      text(175,1001,armName,32,368,ink,760)
      down(320,1037,39)
      rect(70,1082,500,94,navy,'none',14)
      glyph('verify',125,1129,mint)
      text(175,1140,check,31,370,white,740)
      for(const [i,x] of [121,519].entries()){
        const c=i===0?plan:memory
        down(x,1179,57,c.solid)
        label(x+(i===0?81:-81),1209,112,feedbackLabels[i],c)
        outcomes(50+i*279,1242,i,261,280)
      }
      arrow('M49 1382 H39 Q20 1382 20 1363 V384 Q20 365 39 365 H64',64,365,'right',plan.solid)
      arrow('M591 1382 H601 Q620 1382 620 1363 V384 Q620 365 601 365 H576',576,365,'left',memory.solid)
    }
    finish()
  }

  // Both predictions consume the observed fixture geometry. In guided mode
  // the gripper command always comes from PocketDP3 (assembly/grounded.py).
  const nodes={
    input:[t('한국어 명령','Korean command'),t('카메라 RGB 영상','Camera RGB frame')],
    model:['OpenDM DM0.5',t('언어·영상 특징','Text and image features')],
    gate:[t('작업 분류와 검증','Validate the task'),t('명령과 작업대 대조','Check the workcell')],
    pose:[t('RGB-D 위치 추정','RGB-D localisation'),t('기본 표식 또는 AprilTag','Markers or AprilTag')],
    pocket:['PocketDP3',t('작업별 위치와 그립','Position and grip')],
    small:[t('소형 궤적 모델','Trajectory model'),t('언어·영상을 보고 예측','Text and visual cues')],
    compare:[t('두 위치 예측 비교','Compare positions'),t('접촉 직전 위치 보정','Refine near contact')],
    ik:[t('역기구학 · IK','Inverse kinematics'),t('관절과 그리퍼 제어','Joint and grip control')],
    umi:[t('UMI 수동 조작','UMI teleoperation'),t('사람에게 제어권 인계','Operator takes over')],
    act:['ACT',t('수동 조작 시연','Manual demos')],
    live:['Live Imitation',t('사람이 개입한 구간','Operator corrections')]
  }
  const hold=t('보류','Hold'),approve=t('승인','Pass')
  function node(key,x,y,w,h,c,ic) {
    const [title,caption]=nodes[key]
    const dark=c===navy
    const color=dark?mint:c?.solid||ink
    rect(x,y,w,h,dark?navy:c?.tint||paper,dark?navy:c?.line||rule,16)
    const centre=x+w/2
    if(ic) glyph(ic,centre,y+47,color)
    const base=ic?y+98:y+h/2-8
    mid(centre,base,title,31,w-29,dark?white:color,740)
    mid(centre,base+42,caption,26,w-23,dark?mint:slate,560)
  }
  function robot(x,y,w,h) {
    rect(x,y,w,h,navy,'none',16)
    arm(x+w/2,y+59,white,mint)
    mid(x+w/2,y+h-22,'MuJoCo',32,w-20,white,770)
  }

  function experiments() {
    start('single-arm-experiments',t('단팔 제어 실험','Single-arm experiments'),
      t('이전 단팔 실험에서는 명령이 승인되면 PocketDP3와 소형 모델의 예측을 비교했습니다. 조작자의 시연은 별도 학습에 쓰였습니다.',
        'Earlier single-arm experiments compared PocketDP3 and a trajectory model after approval. Separate training runs used operator demonstrations.'),
      narrow?640:1560,narrow?1438:958,t('이전 실험  /  자동 제어와 수동 개입','Earlier work  /  Control and intervention'))
    const routes=t('성공한 시연으로 학습','Train on successful runs')
    if(!narrow) {
      node('input',36,152,284,147)
      across(323,225,35)
      node('model',364,152,312,147,navy)
      across(679,225,36)
      node('gate',721,152,324,147)
      across(1048,225,99,human.solid)
      mid(1098,199,hold,27,94,human.solid,740)
      // Decision and calibration meet before the two predictors diverge.
      wire('M883 301 V377 H197 Q178 377 178 396 V447')
      across(318,377,44)
      label(965,341,108,approve,memory)
      for(const x of [520,883]){
        circle(x,377,7,ink)
        down(x,377,65)
      }
      node('pose',36,448,284,175,null,'tag')
      node('pocket',364,448,312,175,memory,'cube')
      node('small',721,448,324,175,memory,'layers')
      wire('M520 626 V668 Q520 684 536 684 H883 M883 626 V684')
      circle(883,684,7,ink)
      down(883,684,52)
      node('compare',721,742,324,172,memory,'aim')
      across(718,828,-36)
      node('ik',364,742,312,172,null,'grip')
      across(361,828,-35)
      robot(36,742,284,172)

      // Manual handoff and live takeover are separate operating modes.
      rect(1153,152,371,762,human.tint,human.line,16)
      glyph('human',1339,216,human.solid)
      mid(1339,295,nodes.umi[0],34,341,human.solid,770)
      mid(1339,345,nodes.umi[1],27,337,ink,570)
      line('M1186 392 H1491',human.line)
      mid(1339,452,routes,27,326,human.solid,720)
      for(const [key,y] of [['act',497],['live',713]]) {
        rect(1180,y,317,166,white,human.line,12)
        mid(1339,y+50,nodes[key][1],26,299,slate,570)
        down(1339,y+71,31,human.solid)
        mid(1339,y+144,nodes[key][0],31,294,human.solid,760)
      }
    } else {
      node('input',22,125,262,123)
      across(287,186,41)
      node('model',334,125,284,123,navy)
      arrow('M476 251 V273 Q476 290 459 290 H227 Q210 290 210 307 V325',210,325)
      node('gate',22,331,376,116)
      arrow('M401 389 H582 Q600 389 600 407 V1181 Q600 1199 582 1199 H555',555,1199,'left',human.solid)
      mid(494,360,hold,29,155,human.solid,700)
      wire('M156 450 V623 H424')
      label(156,523,134,approve,memory)
      node('pose',239,480,309,112,null)
      down(394,594,26)
      circle(394,623,7,ink)
      for(const x of [156,424]) down(x,623,34)
      node('pocket',22,663,250,117,memory)
      node('small',298,663,250,117,memory)
      wire('M156 782 V813 H424 V782')
      circle(290,813,7,ink)
      down(290,813,30)
      node('compare',22,849,250,184,memory,'aim')
      across(275,940,27)
      node('ik',308,849,240,184,null,'grip')
      down(428,1036,26)
      rect(22,1068,526,82,navy,'none',12)
      glyph('cube',184,1109,mint)
      text(236,1121,'MuJoCo',34,266,white,750)
      rect(22,1169,526,61,human.tint,human.line,12)
      mid(285,1210,nodes.umi[0],30,479,human.solid,770)
      mid(320,1276,routes,27,528,human.solid,640)
      node('act',22,1300,267,115,human)
      node('live',309,1300,309,115,human)
    }
    finish()
  }
  concept()
  experiments()
}
