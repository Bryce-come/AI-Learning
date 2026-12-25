// Records are independent of editor drafts and are never sent to a server.
const $=(s,root=document)=>root.querySelector(s);
const all=(s,root=document)=>Array.from(root.querySelectorAll(s));
const {base,syllabus}=document.body.dataset;
const revisions=new Map(syllabus.split(' ').map(entry=>entry.split('@')));
const ids=[...revisions.keys()];
const current=$('.playground')?.dataset.job;
const prefix='ai-exercise-v1-';
const records=new Map();
const unsaved=new Set();
const labels={new:'未作答',mistakes:'待复习',pass:'已通过',fixed:'已订正'};
const stamp=v=>Number.isSafeInteger(v)&&v>0?v:0;
const state=r=>!r.attempts?'new':!r.passed?'mistakes':r.errors?'fixed':'pass';
const matches=(r,filter)=>filter==='all' || (filter==='pass'?r.passed:state(r)===filter);
const record=id=>records.get(id);
const link=(id,review='')=>base+'run/'+id+'/'+(review?'?review='+review:'')+'#quiz';
function warn(){
  const box=$('#storage-status');
  const note=$('.quiz-end span');
  if(note) note.textContent='进度暂时无法保存';
  if(box) box.textContent='浏览器无法保存进度。本页仍可答题，离开后新记录会丢失。';
}
function read(id){
  if(unsaved.has(id)) return record(id);
  let raw,r;
  try{raw=localStorage.getItem(prefix+id);}catch{warn();}
  try{r=JSON.parse(raw);}catch{/* Ignore one damaged record without losing the rest. */}
  const rev=revisions.get(id);
  const result={rev,visited:stamp(r?.visited),ran:stamp(r?.ran),attempts:0,errors:0};
  if(r?.rev===rev && stamp(r.attempts) && [0,1,2].includes(r.choice) &&
    [0,1,2].includes(r.offset) && typeof r.passed==='boolean' &&
    r.errors===stamp(r.errors) && r.errors<=r.attempts &&
    (r.passed?r.errors<r.attempts:r.errors>0)){
    Object.assign(result,{attempts:r.attempts,errors:r.errors,passed:r.passed,choice:r.choice,offset:r.offset});
  }
  return result;
}
function update(fn){
  const r=read(current);
  fn(r);
  r.visited=Date.now();
  records.set(current,r);
  try{localStorage.setItem(prefix+current,JSON.stringify(r));}
  catch{unsaved.add(current);warn();}
  render();
}
function nextFrom(list,from){
  return list.find(id=>id>from) || list[0];
}
function render(){
  const passed=ids.filter(id=>record(id).passed).length;
  const wrong=ids.filter(id=>state(record(id))==='mistakes');
  const fresh=ids.filter(id=>!record(id).attempts);
  for(const a of all('[data-total]')) a.textContent=`学习进度 · ${passed}/${ids.length}`;
  for(const a of all('[data-wrong]')) a.textContent='错题本 · '+wrong.length;
  for(const badge of all('[data-topic-id]')){
    const r=record(badge.dataset.topicId);
    badge.dataset.state=state(r);
    badge.textContent=r.attempts?labels[state(r)]:r.ran?'运行成功':r.visited?'已看':'';
  }
  for(const shortcut of all('[data-group]')){
    const group=shortcut.dataset.group.split(' ');
    const done=group.filter(id=>record(id).passed).length;
    const review=group.find(id=>wrong.includes(id));
    const todo=group.find(id=>fresh.includes(id));
    const status=review?'mistakes':todo?'new':'pass';
    const count=done+'/'+group.length;
    shortcut.dataset.state=status;
    shortcut.href=chapterLink(review||todo||group[0]);
    const verb=review?'复习':todo?'练习':'重练';
    $('span',shortcut).textContent=done||review?verb+' '+count:group.length+' 道练习';
    shortcut.title=shortcut.dataset.lessonName+'，已通过 '+count+'，'+(review?'复习错题':todo?'继续练习':'重新练习');
    shortcut.setAttribute('aria-label',shortcut.title);
  }
  if(current) renderQuiz(record(current),wrong,fresh);
  if($('.progress-page')) renderProgress(passed,wrong,fresh);
}

// A submitted answer is locked. Starting a retry never clears the previous grade.
const form=$('#quiz');
const choices=all('.choice');
const params=new URLSearchParams(location.search);
const inReview=params.get('review');
const within=params.get('practice')==='chapter'?form?.dataset.members.split(' '):null;
const chapterLink=id=>base+'run/'+id+'/?practice=chapter#quiz';
let reviewing=!!(inReview||within);
let offset=0;
let locked=false;
function prepare(r,retry){
  locked=!!r.attempts&&!retry;
  offset=r.offset??0;
  if(retry && r.attempts) offset=(offset+1+Math.floor(Math.random()*2))%3;
  for(let pos=0;pos<choices.length;pos++){
    const item=choices[(pos+offset)%3];
    $('b',item).textContent='ABC'[pos];
    const input=$('input',item);
    input.checked=locked && Number(input.value)===r.choice;
    input.disabled=locked;
    $('#choices').append(item);
  }
  $('.hint',form).open=false;
}
function renderQuiz(r,wrong,fresh){
  const status=state(r);
  $('#quiz-count').textContent=labels[status]+(r.attempts?` · 已答 ${r.attempts} 次，答错 ${r.errors} 次`:'');
  $('#quiz-count').dataset.state=status;
  $('#grade').hidden=locked;
  $('#grade').disabled=locked||!$('input:checked',form);
  $('#retry').hidden=$('#feedback').hidden=!locked;
  const key=Number(form.dataset.key);
  const correct=locked && key===r.choice;
  for(const [i,item] of choices.entries()){
    const ok=locked && i===key;
    const bad=locked && !correct && i===r.choice;
    item.classList.toggle('ok',ok);
    item.classList.toggle('bad',bad);
    $('em',item).textContent=ok?'正确答案':bad?'你的选择':'';
  }
  const judgement=$('#judgement');
  const verdict=$('.verdict',form);
  verdict.hidden=!locked;
  verdict.dataset.state=status;
  judgement.textContent='';
  if(!locked) return;
  const letter=$('b',choices[key]).textContent;
  judgement.dataset.state=status;
  judgement.textContent=correct?(r.errors?'回答正确，这道题已订正。':'回答正确！'):'本次未答对，正确答案是 '+letter+'。已加入错题本。';
  const follow=$('#follow');
  if(within){
    const others=within.filter(id=>id!==current);
    const retry=nextFrom(others.filter(id=>wrong.includes(id)),current);
    const next=nextFrom(others.filter(id=>fresh.includes(id)),current);
    const target=retry||next;
    follow.href=target?chapterLink(target):base+'progress/'+(correct?'':'#mistakes');
    follow.textContent=retry?'复习本章下一道 →':next?'本章下一道 →':correct?'本章已通过，查看进度 →':'回到错题本 →';
    return;
  }
  const more=wrong.filter(id=>id!==current && (!inReview||inReview==='all'||id.startsWith(inReview+'/')));
  const reviewNext=nextFrom(more,current);
  if(reviewNext && (inReview||!correct||r.errors)){
    follow.href=link(reviewNext,inReview||'all');
    follow.textContent='复习下一道 →';
  }else if(inReview || !fresh.length || !correct){
    follow.href=base+'progress/'+(wrong.length?'#mistakes':'');
    follow.textContent=wrong.length?'查看待复习题目 →':'查看学习进度 →';
  }else{
    follow.href=link(nextFrom(fresh,current));
    follow.textContent='下一道未答题 →';
  }
}
if(form){
  form.addEventListener('change',()=>{$('#grade').disabled=locked||!$('input:checked',form);});
  form.addEventListener('submit',event=>{
    event.preventDefault();
    const checked=$('input:checked',form);
    if(locked || !checked) return;
    const choice=Number(checked.value);
    reviewing=false;
    update(r=>{
      r.attempts++;
      r.choice=choice;
      r.offset=offset;
      r.passed=choice===Number(form.dataset.key);
      if(!r.passed) r.errors++;
      prepare(r,false);
    });
    $('#judgement').focus({preventScroll:true});
    $('#feedback').scrollIntoView({block:'nearest'});
  });
  $('#retry').onclick=()=>{
    reviewing=true;
    prepare(record(current),true);
    render();
    $('#choices input').focus({preventScroll:true});
    form.scrollIntoView({block:'nearest'});
  };
  window.addEventListener('ai-run-success',()=>update(r=>{r.ran=Date.now();}));
}

const filters=all('.book-switch button');
const volume=$('#volume-filter');
const rows=new Map(all('[data-item]').map(row=>[row.dataset.item,row]));
const chapters=all('.study-chapter');
let activeFilter='all';
let lastView;
const shownChapters=()=>chapters.filter(c=>!c.hidden);
function labelExpand(){
  $('#expand').textContent=shownChapters().some(c=>!c.open)?'全部展开':'全部收起';
}
function renderProgress(passed,wrong,fresh){
  const percent=n=>n*100/ids.length+'%';
  $('#passed').textContent=passed;
  $('#percentage').textContent=Math.round(passed*100/ids.length)+'%';
  $('#track-ok').style.width=percent(passed);
  $('#track-review').style.width=percent(wrong.length);
  const visited=ids.filter(id=>record(id).visited);
  $('#visited').textContent=visited.length;
  $('#executed').textContent=ids.filter(id=>record(id).ran).length;
  $('#answered').textContent=ids.length-fresh.length;
  const lesson=$('#recent-lesson');
  let n;
  try{n=localStorage.getItem('ai-lesson');}catch{warn();}
  lesson.hidden=!chapters.some(c=>c.dataset.chapter===n);
  if(!lesson.hidden){
    lesson.textContent='上次阅读 · 第 '+n+' 章';
    lesson.href=base+'lesson/'+n+'/';
  }
  const recent=visited.sort((a,b)=>record(b).visited-record(a).visited)[0];
  if(recent){
    $('#resume-label').textContent='上次学习 · 第 '+Number(recent.slice(0,2))+' 篇 · 实验 '+recent.slice(-2);
    $('#resume-title').textContent=$('.topic-name',rows.get(recent)).textContent;
    $('#resume').textContent='继续上次实验';
    $('#resume').href=base+'run/'+recent+'/';
  }else{
    $('#resume-label').textContent='从第一题开始';
    $('#resume-title').textContent=$('.topic-name',rows.get(ids[0])).textContent;
    $('#resume').textContent='开始学习';
    $('#resume').href=base+'run/'+ids[0]+'/';
  }
  const next=recent && !record(recent).attempts?recent:nextFrom(fresh,recent);
  $('#next').hidden=!next && !wrong.length;
  $('#next').href=next?link(next):wrong.length?link(wrong[0],'all'):base+'labs/';
  $('#next').textContent=next?'继续答题 →':'去复习错题 →';
  for(const b of all('[data-volume]')){
    const cells=all('[data-cell]',b);
    const group=cells.map(cell=>record(cell.dataset.cell));
    const count=group.filter(r=>r.passed).length+'/'+group.length;
    const pending=group.filter(r=>state(r)==='mistakes').length;
    for(const [i,cell] of cells.entries()){
      cell.dataset.state=state(group[i]);
      cell.title=$('.topic-name',rows.get(cell.dataset.cell)).textContent+' · '+labels[cell.dataset.state];
    }
    $('small',b).textContent=count;
    b.setAttribute('aria-label',b.title+'，通过 '+count+'，待复习 '+pending);
  }
  for(const [id,row] of rows){
    const r=record(id);
    const status=state(r);
    row.dataset.state=status;
    $('[data-run]',row).textContent=r.ran?'运行成功':r.visited?'已看':'未看';
    $('.topic-state strong',row).textContent=labels[status];
    $('.topic-state small',row).textContent=r.attempts?`答 ${r.attempts} 次 · 错 ${r.errors} 次`:'';
    const action=$('.topic-action',row);
    action.href=link(id,r.attempts?volume.value||'all':'');
    action.textContent=status==='mistakes'?'重新作答':r.passed?'再练一次':'去作答';
    $('.topic-name',row).title=r.attempts?'查看上次作答和解析':'打开思考题';
  }
  filterBook();
}
function filterBook(){
  const pool=ids.filter(id=>!volume.value||id.startsWith(volume.value+'/'));
  const selected=pool.filter(id=>matches(record(id),activeFilter));
  const view=volume.value+'/'+activeFilter;
  for(const b of all('[data-volume]')) b.setAttribute('aria-pressed',String(b.dataset.volume===volume.value));
  for(const b of filters){
    b.setAttribute('aria-pressed',String(b.dataset.filter===activeFilter));
    $('span',b).textContent=pool.filter(id=>matches(record(id),b.dataset.filter)).length;
  }
  for(const [id,row] of rows) row.hidden=!selected.includes(id);
  for(const section of [...chapters,...all('.study-part')]){
    const items=all('[data-item]',section);
    section.hidden=items.every(row=>row.hidden);
    const group=items.map(row=>record(row.dataset.item));
    const passed=group.filter(r=>r.passed).length;
    const pending=group.filter(r=>state(r)==='mistakes').length;
    const chapter=section.matches('details');
    const counter=chapter?$('summary small',section):$('h3 span',section);
    counter.textContent=`通过 ${passed}/${items.length}`+(pending?' · 待复习 '+pending:'');
    counter.dataset.state=pending?'mistakes':passed===group.length?'pass':'new';
  }
  if(view!==lastView){
    const first=shownChapters()[0];
    for(const c of chapters) c.open=!c.hidden&&(c===first||activeFilter!=='all'||!!volume.value);
    lastView=view;
  }
  const wrong=activeFilter==='mistakes';
  $('#book-heading').textContent=wrong?'错题本':'知识点清单';
  $('#filter-summary').textContent=`共 ${selected.length} 道题`;
  $('#expand').hidden=!selected.length;
  labelExpand();
  $('#start-review').hidden=!wrong||!selected.length;
  if(wrong && selected.length) $('#start-review').href=link(selected[0],volume.value||'all');
  $('#no-matches').hidden=!!selected.length;
  $('#no-matches').textContent=wrong?'这里没有待复习的错题。答错后会自动收录，订正后可以在「已订正」中回看。':
    activeFilter==='new'?'已全部作答，可以回看解析或复习错题。':'当前范围没有符合条件的题目，试试其他筛选条件。';
}
function selectFilter(){
  const hash=location.hash.slice(1);
  activeFilter=filters.some(b=>b.dataset.filter===hash)?hash:'all';
}
if(volume){
  selectFilter();
  for(const b of filters) b.onclick=()=>{
    history.replaceState(null,'','#'+b.dataset.filter);
    selectFilter();
    filterBook();
  };
  window.addEventListener('hashchange',()=>{selectFilter(); filterBook();});
  volume.onchange=filterBook;
  for(const b of all('[data-volume]')) b.onclick=()=>{
    volume.value=volume.value===b.dataset.volume?'':b.dataset.volume;
    filterBook();
    if($('#filter-summary').getBoundingClientRect().bottom>innerHeight){
      volume.focus({preventScroll:true});
      $('.topic-book').scrollIntoView({block:'start'});
    }
  };
  for(const c of chapters) c.ontoggle=labelExpand;
  $('#expand').onclick=()=>{
    const visible=shownChapters();
    const open=visible.some(c=>!c.open);
    for(const c of visible) c.open=open;
    labelExpand();
  };
}

function load(initial){
  const previous=record(current);
  for(const id of ids) records.set(id,read(id));
  const r=record(current);
  if(current && (initial||previous.attempts!==r.attempts||previous.choice!==r.choice||previous.offset!==r.offset)){
    prepare(r,reviewing);
  }
  if(current && initial) update(()=>{});
  else render();
}
load(true);
window.addEventListener('storage',e=>{
  if(!e.key||e.key==='ai-lesson'||e.key.startsWith(prefix)) load(false);
});
window.addEventListener('pageshow',e=>{if(e.persisted) load(false);});
