const notebook=await window.courseReady;
const $ = (selector,root=document) => root.querySelector(selector);
const all = (selector,root=document) => [...root.querySelectorAll(selector)];
const {base,lesson} = document.body.dataset;
const store = (key,value) => {
  try {
    if (value!==undefined) localStorage.setItem('ai-'+key,value);
    else return localStorage.getItem('ai-'+key);
  } catch { /* Reading and navigation also work with storage disabled. */ }
};
let toastTimer;
function notice(message) {
  const box=$('#notice');
  box.textContent=message;
  clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>box.textContent='',2200);
}
function switchTheme() {
  const next=document.documentElement.dataset.mode==='dark'?'light':'dark';
  document.documentElement.dataset.mode=next;
  store('mode',next);
  notice(next==='dark'?'已切换到深色模式':'已切换到浅色模式');
}
$('[data-theme]').onclick=switchTheme;
for (const button of all('[data-open]')) button.onclick=()=>openDialog(button.dataset.open);
for (const dialog of all('dialog')) {
  dialog.addEventListener('click',event=>{
    if(!event.defaultPrevented&&(event.target===dialog || event.target.closest('[data-close],a[href]'))) dialog.close();
  });
}
function openDialog(id) {
  const dialog=$('#'+id);
  dialog.showModal();
  if(id==='site-search') {
    $('#query').focus();
    loadSearch();
  }
  if (id==='menu') $('.current',dialog)?.scrollIntoView({block:'nearest'});
}
document.addEventListener('keydown',event=>{
  if (event.isComposing || $('dialog[open]') || event.target.matches('input,textarea,[contenteditable]')) return;
  if (event.key==='/' || ((event.ctrlKey||event.metaKey) && event.key.toLowerCase()==='k')) {
    event.preventDefault();
    openDialog('site-search');
  }
});

if (lesson) notebook.visit(lesson,location.hash.slice(1));
else if ($('[data-start]')) {
  const updateStart=()=>{
    const n=notebook.place?.lesson;
    if (n && /^([01]\d|2[0-7])$/.test(n) && n!=='00') {
      const url=base+'lesson/'+n+'/';
      $('[data-start]').href=url+(notebook.place.section?'#'+notebook.place.section:'');
      $('.unit.recent')?.classList.remove('recent');
      $('[data-start] span').textContent='继续学习 · '+n;
      $(`.unit[href="${url}"]`)?.classList.add('recent');
    }
  };
  updateStart();
  window.addEventListener('ai-notebook',updateStart);
  const volumes=all('.volume');
  const toggle=$('[data-toggle]');
  const updateToggle=()=>{
    const expand=volumes.some(d=>!d.open);
    $('span',toggle).textContent=expand?'全部展开':'全部收起';
    toggle.classList.toggle('expand',expand);
    toggle.setAttribute('aria-expanded',String(!expand));
  };
  toggle.onclick=()=>{
    const open=volumes.some(d=>!d.open);
    for(const d of volumes) d.open=open;
    updateToggle();
  };
  for (const v of volumes) v.addEventListener('toggle',updateToggle);
}

// Search stays in this tab. The index is downloaded only on first use.
const query=$('#query'), results=$('.results'), statusLine=$('.search-status');
let index,loading,choice=-1;
const norm=s=>s.normalize('NFKC').toLowerCase();
async function loadSearch() {
  if (index) {find(); query.select(); return;}
  if (loading) return;
  loading=true;
  statusLine.textContent='正在加载课程索引…';
  try {
    const response=await fetch(base+'search.json');
    if (!response.ok) throw Error();
    index=(await response.json()).map(rec=>({...rec,t:norm(rec.title),h:norm(rec.section),s:norm(rec.text)}));
    find();
  } catch {
    statusLine.textContent='索引加载失败，请检查连接后重试。';
    const b=document.createElement('button');
    b.textContent='重新加载';
    b.onclick=loadSearch;
    results.replaceChildren(b);
  } finally { loading=false; }
}
function highlight(parent,text,words) {
  const lower=norm(text);
  let pos=0;
  while(pos<text.length) {
    const match=words.map(w=>[lower.indexOf(w,pos),w.length]).filter(([p])=>p>=0).sort((a,b)=>a[0]-b[0])[0];
    if (!match) { parent.append(text.slice(pos)); break; }
    const [i,n]=match;
    const mark=document.createElement('mark');
    mark.textContent=text.slice(i,i+n);
    parent.append(text.slice(pos,i),mark);
    pos=i+n;
  }
}
function find() {
  if(!index) return;
  choice=-1;
  results.replaceChildren();
  results.scrollTop=0;
  const text=norm(query.value.trim());
  if(!text){
    const label=document.createElement('p');
    label.textContent='试试这些关键词';
    results.append(label);
    for(const w of ['反向传播','注意力机制','LoRA','RAG','ONNX','光伏预测']) {
      const b=document.createElement('button');
      b.textContent=w;
      b.onclick=()=>{query.value=w;find();query.focus();};
      results.append(b);
    }
    statusLine.textContent='搜索全部讲义、实验代码、配套资料和自测解析';
    return;
  }
  const words=[...new Set(text.split(/\s+/))];
  const hits=[];
  for(const r of index) {
    let score=0;
    for(const w of words) {
      const section=r.h.includes(w),body=r.s.includes(w),title=r.t.includes(w);
      if (!section && !body && !title) { score=0;break; }
      score+=20*section+8*title+Math.min(6,body?r.s.split(w,7).length-1:0);
    }
    if(!score) continue;
    // A title-only hit belongs to the document, not to every section in it.
    if(r.url.includes('#') && !words.some(w=>r.s.includes(w)||r.h.includes(w))) continue;
    hits.push({r,score:score+Number(r.kind==='讲义')*3+Number(!r.url.includes('#'))*4});
  }
  hits.sort((a,b)=>b.score-a.score);
  statusLine.textContent=hits.length?`找到 ${hits.length} 处匹配，按 ↑ ↓ 选择，回车打开`:'没有匹配的内容，试试更短的词或英文缩写。';
  let start=0;
  function more() {
    $('.more',results)?.remove();
    for(const {r} of hits.slice(start,start+24)){
      const a=document.createElement('a');
      a.href=base+r.url;
      const h=document.createElement('strong');
      highlight(h,r.title+(r.section?' / '+r.section:''),words);
      const small=document.createElement('small');
      small.textContent=r.kind;
      const p=document.createElement('p');
      const offset=Math.min(...words.map(w=>r.s.indexOf(w)).filter(n=>n>=0),r.s.length);
      const left=offset===r.s.length?0:Math.max(0,offset-34);
      highlight(p,(left?'…':'')+r.text.slice(left,left+125)+(left+125<r.text.length?'…':''),words);
      a.append(small,h,p);
      a.onclick=()=>{
        try { sessionStorage.setItem('ai-hit',JSON.stringify({url:a.href,words})); } catch {}
        if(a.pathname===location.pathname) setTimeout(revealHit,30);
      };
      results.append(a);
    }
    start+=24;
    if(start<hits.length){
      const b=document.createElement('button');
      b.className='more';
      b.textContent='显示更多结果';
      b.onclick=more;
      results.append(b);
    }
  }
  more();
}
function revealHit() {
  let target;
  try {
    target=JSON.parse(sessionStorage.getItem('ai-hit'));
    sessionStorage.removeItem('ai-hit');
  } catch {return;}
  if (!target || target.url!==location.href) return;
  const nodes=all('.prose > *');
  const index=location.hash?nodes.findIndex(el=>el.id===location.hash.slice(1)):0;
  for(const el of nodes.slice(Math.max(index,0))) {
    if (index>=0 && el!==nodes[index] && el.classList.contains('anchor')) break;
    if (!target.words.some(w=>norm(el.textContent).includes(w))) continue;
    if(el.matches('details')) el.open=true;
    if(el.getBoundingClientRect().top>innerHeight*.7) el.scrollIntoView({block:'start'});
    el.classList.add('found');
    setTimeout(()=>el.classList.remove('found'),3000);
    break;
  }
}
window.addEventListener('pageshow',()=>setTimeout(revealHit,90));
query.oninput=find;
query.maxLength=128;
query.onkeydown=e=>{
  if (e.isComposing) return;
  const items=all('a',results);
  if(!items.length) return;
  if(e.key==='Enter') { e.preventDefault();items[Math.max(choice,0)].click();return; }
  if(!['ArrowDown','ArrowUp'].includes(e.key)) return;
  e.preventDefault();
  items[choice]?.classList.remove('chosen');
  choice=(Math.max(-1,choice)+(e.key==='ArrowDown'?1:choice<0?0:-1)+items.length)%items.length;
  items[choice].classList.add('chosen');
  items[choice].scrollIntoView({block:'nearest'});
};

async function copyText(value,message) {
  try {await navigator.clipboard.writeText(value);notice(message);}
  catch {window.prompt('请手动复制',value);}
}
for (const btn of all('[data-wrap]')) btn.onclick=()=>{
  const on=btn.closest('.program').classList.toggle('wrap-code');
  btn.setAttribute('aria-pressed',String(on));
  $('span',btn).textContent=on?'取消换行':'自动换行';
};
for (const btn of all('[data-copy]')) btn.onclick=()=>copyText($('code',btn.closest('.program')).textContent,'代码已复制');
if($('[data-share]')) $('[data-share]').onclick=async()=>{
  if(navigator.share) {
    try {await navigator.share({title:document.title,url:location.href});return;}
    catch(err){if(err.name==='AbortError') return;}
  }
  copyText(location.href,'页面链接已复制');
};
for (const b of all('[data-top]')) b.onclick=()=>window.scrollTo(0,0);

const viewer=$('#viewer'), image=$('.zoom-area img');
let scale=1;
function zoom(factor){
  scale=Math.max(1,Math.min(6,factor));
  image.style.width=scale*100+'%';
  $('[data-less]').disabled=scale<=1;
  $('[data-more]').disabled=scale>=6;
}
document.addEventListener('click',e=>{
  const b=e.target.closest('.figure');
  if(!b) return;
  const src=$('img',b);
  image.src=src.src;
  image.alt=src.alt;
  $('.dialog-title span',viewer).textContent=src.alt;
  viewer.showModal();
  zoom(innerWidth<650?2:1);
  image.parentElement.scrollTo(0,0);
});
$('[data-more]').onclick=()=>zoom(scale*1.5);
$('[data-less]').onclick=()=>zoom(scale/1.5);
image.onclick=()=>zoom(scale>1?1:2);

if ($('article')) {
  const toc=all('.toc .outline a');
  const heads=toc.map(a=>$(a.hash));
  const side=$('.sidebar');
  const current=$('.current',side);
  if(current && current.offsetTop > side.clientHeight-120) {
    const parent=current.closest('details');
    side.scrollTop=Math.max(0,(parent || current).offsetTop-20);
  }
  if (window.ResizeObserver) {
    const observer=new ResizeObserver(entries=>{
      for(const {target} of entries) {
        const wide=target.scrollWidth>target.clientWidth+2;
        target.classList.toggle('overflow',wide);
        if(wide) target.setAttribute('aria-label','可横向滚动');
        else target.removeAttribute('aria-label');
      }
    });
    for (const el of all('.equation,.scroll-table')) observer.observe(el);
  }
  let last=-1,waiting=false,hasScrolled=false;
  function update() {
    const max=document.documentElement.scrollHeight-innerHeight;
    $('.read-progress').style.transform=`scaleX(${Math.max(0,Math.min(1,scrollY/Math.max(1,max)))})`;
    const selected=scrollY>=max-2?heads.length-1:heads.findLastIndex(h=>h.getBoundingClientRect().top<=130);
    if(last!==selected){
      if(lesson&&hasScrolled) notebook.visit(lesson,heads[selected]?.id||'');
      toc[last]?.classList.remove('selected');
      const a=toc[selected];
      if(a) {
        a.classList.add('selected');
        const box=$('.toc');
        if (a.offsetTop<box.scrollTop || a.offsetTop>box.scrollTop+box.clientHeight-40) box.scrollTop=a.offsetTop-80;
      }
      last=selected;
    }
    waiting=false;
  }
  update();
  addEventListener('scroll',()=>{
    hasScrolled=true;
    if(!waiting) requestAnimationFrame(update);
    waiting=true;
  },{passive:true});
}
