// Pure data operations shared by the editor, the import screen and the sync queue.
// Counts are grow-only per source. Receiving the same snapshot twice is harmless.
export const exercise='ai-exercise-v1-',draft='ai-code-',reading='ai-bookmark-v1';
export const maxCodeBytes=192*1024;
export const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const integer=n=>Number.isSafeInteger(n)&&n>=0;
const time=n=>integer(n)&&n<=Date.now()+86400000?n:0;
const sourceKey=s=>/^[0-9a-f-]{32,36}$/.test(s);
const validChoice=n=>[0,1,2].includes(n);
const validAnswer=r=>validChoice(r.choice)&&validChoice(r.offset)&&typeof r.passed==='boolean';
const blank=rev=>({rev,visited:0,ran:0,attempts:0,errors:0});
const compare=(a,b)=>a<b?-1:a>b?1:0;
function totals(r){
  let attempts=0,errors=0;
  for(const [n,x] of Object.values(r.counts)){
    attempts+=n;
    errors+=x;
  }
  r.attempts=attempts;
  r.errors=errors;
  return r;
}
export function progress(raw,rev,source){
  const r=blank(rev);
  r.visited=time(raw?.visited);
  r.ran=time(raw?.ran);
  if(!raw||raw.rev!==rev||!integer(raw.attempts)||!raw.attempts||!integer(raw.errors)||
     !validAnswer(raw)||raw.errors>raw.attempts||(raw.passed?raw.errors===raw.attempts:!raw.errors)) return r;
  let counts={};
  if(raw.counts && typeof raw.counts==='object'){
    for(const [s,pair] of Object.entries(raw.counts)){
      if(sourceKey(s)&&Array.isArray(pair)&&pair.length===2&&pair.every(integer)&&pair[1]<=pair[0]) counts[s]=pair;
    }
  }
  const sum=totals({counts});
  // Legacy records have one aggregate and no per-device totals or answer time.
  if(sum.attempts!==raw.attempts||sum.errors!==raw.errors){
    if(!sourceKey(source)) return r;
    counts={[source]:[raw.attempts,raw.errors]};
  }
  return totals({...r,counts,answered:time(raw.answered)||r.visited,choice:raw.choice,offset:raw.offset,passed:raw.passed});
}

export function recordAttempt(r,source,choice,offset,passed,now=Date.now()){
  const [n,x]=r.counts?.[source]||[0,0];
  r.counts={...r.counts,[source]:[n+1,x+Number(!passed)]};
  Object.assign(r,{choice,offset,passed,answered:Math.max(now,(r.answered||0)+1)});
  totals(r);
}
export function mergeProgress(a,b){
  if(a.rev!==b.rev) throw Error('题目版本不一致，请刷新课程');
  const r=blank(a.rev);
  r.visited=Math.max(a.visited,b.visited);
  r.ran=Math.max(a.ran,b.ran);
  if(!a.attempts&&!b.attempts) return r;
  const counts={};
  const sources=new Set([...Object.keys(a.counts||{}),...Object.keys(b.counts||{})]);
  for(const s of [...sources].sort()){
    const left=a.counts?.[s]||[0,0],right=b.counts?.[s]||[0,0];
    counts[s]=left[0]>right[0]||left[0]===right[0]&&left[1]>=right[1]?left:right;
  }
  // A new visit or successful run must never replace an answer on the other device.
  const key=x=>JSON.stringify([x.choice,x.offset,x.passed]);
  const diff=(a.answered||0)-(b.answered||0)||compare(key(a),key(b));
  const {answered,choice,offset,passed}=!b.attempts||a.attempts&&diff>=0?a:b;
  return totals({...r,counts,answered,choice,offset,passed});
}
export function bookmark(v){
  if(typeof v?.lesson!=='string'||!/^(0[1-9]|1\d|2[0-7])$/.test(v.lesson)) return null;
  return {lesson:v.lesson,at:time(v.at),section:typeof v.section==='string'&&/^s-\d{1,4}$/.test(v.section)?v.section:''};
}
export const newer=(a,b)=>!a?b:!b?a:(a.at-b.at||compare(JSON.stringify(a),JSON.stringify(b)))>=0?a:b;

export function cleanValue(key,value,revisions,source){
  if(key===reading) return bookmark(value);
  if(typeof key!=='string') return;
  if(key.startsWith(draft)&&revisions.has(key.slice(draft.length))){
    if(value===null||typeof value==='string') return value;
  }
  if(key.startsWith(exercise)&&revisions.has(key.slice(exercise.length))&&value&&typeof value==='object'){
    return progress(value,revisions.get(key.slice(exercise.length)),source);
  }
}

// Three-way merge. The absent key (undefined) and a deliberate reset (null)
// are distinct. An empty file is valid student code.
export function reconcile(key,local,remote,base){
  if(local===undefined||equal(local,base)||equal(local,remote)) return {value:remote};
  if(remote===undefined||equal(remote,base)) return {value:local};
  if(key===reading) return {value:newer(local,remote)};
  if(key.startsWith(exercise)) return {value:mergeProgress(local,remote)};
  return {value:local,conflict:true};
}

export function exportGuest(get,revisions,source){
  const items={};
  let invalid=0;
  for(const id of revisions.keys()){
    const answer=get(exercise+id);
    const text=get(draft+id);
    if(answer!==null){
      try{
        const r=progress(JSON.parse(answer),revisions.get(id),source);
        if(r.visited||r.ran||r.attempts) items[exercise+id]=r;
        else invalid++;
      }catch{invalid++;}
    }
    if(text!==null) items[draft+id]=text;
  }
  let place;
  try{place=bookmark(JSON.parse(get(reading)));}catch{invalid++;}
  place??=bookmark({lesson:get('ai-lesson')});
  if(place) items[reading]=place;
  return {format:'ai-learning-1',source,items,invalid};
}
export function parseBackup(data,revisions){
  if(data?.format!=='ai-learning-1'||!sourceKey(data.source)||!data.items||typeof data.items!=='object') throw Error('请选择 AI 学习笔记导出的备份文件');
  const items={};
  for(const [key,raw] of Object.entries(data.items)){
    const value=cleanValue(key,raw,revisions,data.source);
    if(value===undefined||key===reading&&!value) throw Error('备份中的记录格式不正确');
    items[key]=value;
  }
  return items;
}
