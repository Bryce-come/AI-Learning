import {Notebook} from './sync-store.js';
import {exercise,draft,reading,parseBackup} from './progress-data.js';

const {cloud,base,syllabus}=document.body.dataset;
const host='https://bryce-come.github.io';
const isCloud=location.origin===cloud;
const revisions=new Map(syllabus.split(' ').map(pair=>pair.split('@')));
const el=id=>document.getElementById(id);
const dialog=el('account'),toggle=el('account-toggle');
const label=toggle.querySelector('span');
const login=el('join');
const statusButton=el('local-account');
const original=location.pathname+location.search+location.hash;
const first=new URL(original,cloud);
first.searchParams.set('welcome','1');
login.href=cloud+'/signin-with-chatgpt?return_to='+encodeURIComponent(first.pathname+first.search+first.hash);
const msg=s=>el('account-notice').textContent=s;
const show=()=>{if(!dialog.open) dialog.showModal();};
const statusText={
  busy:['同步中','正在与云端核对记录…'],
  pending:['待同步','已在本机保存，等候同步。'],
  ok:['已同步','学习进度、答题记录和实验代码已同步。'],
  limited:['存储受限','浏览器无法写入本地存储。离开前请确认同步成功并导出备份。'],
  offline:['待重试','暂时无法同步，记录已在本机排队。联网后会自动重试。'],
  conflict:['比较版本','两份代码有差异。请先比较，再决定保留哪一版。其他实验照常同步。'],
  large:['代码过大','超过 192 KiB 的单份代码只保存在本机，请导出备份。'],
  expired:['请登录','登录已过期或账号已切换。同步已暂停，请重新登录原账号。']
};
let book,account,transfer,incoming,leaving=false;
const sessionKey='ai-active-v1';
function session(){
  try{return localStorage.getItem(sessionKey);}catch{return null;}
}
function stats(items){
  const keys=Object.keys(items);
  const answers=keys.filter(k=>k.startsWith(exercise)&&items[k].attempts);
  return `已作答 ${answers.length} 题，待复习 ${answers.filter(k=>!items[k].passed).length} 题，代码草稿 ${keys.filter(k=>k.startsWith(draft)&&items[k]!=null).length} 份`;
}
function notify(state){
  if(book?.expired&&state!=='expired') return;
  const [badge,text]=statusText[state];
  toggle.dataset.sync=state;
  label.textContent=badge;
  if(statusButton&&account) statusButton.textContent='云端 · '+badge;
  toggle.title=toggle.ariaLabel='学员账号 · '+badge;
  el('sync-message').textContent=text;
  el('sync-now').disabled=state==='busy';
  if(account) window.dispatchEvent(new CustomEvent('ai-sync',{detail:state}));
  if(state==='expired'){
    incoming=transfer=null;
    el('member-name').textContent='账号已切换或登录已过期';
    el('record-stats').textContent=el('incoming-text').textContent='';
    el('incoming').hidden=true;
    el('leave').hidden=true;
    msg('');
    for(const modal of document.querySelectorAll('dialog[open]')) if(modal!==dialog) modal.close();
    for(const node of document.body.children) if(node!==dialog) node.style.setProperty('display','none','important');
    el('sync-now').textContent='重新登录';
    dialog.querySelector('.transfer').hidden=true;
    el('conflicts').replaceChildren();
    el('conflicts').snapshot=null;
    dialog.querySelector('[data-close]').hidden=true;
    dialog.addEventListener('cancel',e=>e.preventDefault());
    dialog.addEventListener('close',()=>show());
    show();
    return;
  }
  if(dialog.open&&state!=='busy'&&state!=='pending') details();
}
function download(name,raw){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([raw],{type:'application/octet-stream'}));
  a.download=name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
function details(){
  if(!book?.active()) return;
  const saved=book.backup();
  el('record-stats').textContent=stats(saved.items)+(saved.invalid?'。有损坏的条目未纳入，原始记录仍在本机。':'');
  if(!account) return;
  const box=el('conflicts');
  const {conflicts,large}=book.pending();
  const current=JSON.stringify(conflicts.map(k=>[k,book.entry(k)]))+large.join(',');
  if(box.snapshot===current) return;
  box.snapshot=current;
  box.replaceChildren();
  for(const key of large){
    const line=document.createElement('p');
    line.textContent='代码过大，未上传 · 实验 '+key.slice(draft.length);
    box.append(line);
  }
  for(const key of conflicts){
    const row=book.entry(key);
    const pair=document.createElement('section');
    const id=key.slice(draft.length);
    const title=document.createElement('h3');
    title.textContent='实验 '+id+' · 两个版本';
    pair.append(title);
    for(const [other,caption] of [[false,'当前'],[true,row.conflict.imported?'导入':'云端']]){
      const value=other?row.conflict.value:row.value;
      const code=document.createElement('pre');
      code.textContent=value===null?'（恢复初始代码）':value||'（空文件）';
      code.tabIndex=0;
      const keep=document.createElement('button');
      keep.className='secondary';
      keep.textContent='保留'+caption+'版';
      keep.onclick=()=>{
        if(!confirm(`将以${caption}版为准。需要两版时，请先分别下载。继续吗？`)) return;
        try{book.resolve(key,other,row);details();msg('已选择'+caption+'版。');}
        catch(e){msg(e.message);details();}
      };
      const save=document.createElement('button');
      save.textContent='下载'+caption+'版';
      save.hidden=value===null;
      save.onclick=()=>download(id.replace('/','-')+'-'+caption+'.py',value);
      pair.append(code,keep,save);
    }
    box.append(pair);
  }
}
async function request(path,body){
  const headers={'X-Course':'1'};
  if(body){
    headers['Content-Type']='application/json';
    headers['X-Learning-Account']=account.id;
  }
  const payload=body&&JSON.stringify(body);
  const res=await fetch('/api/'+path,{method:body?'POST':'GET',headers,credentials:'same-origin',
    cache:'no-store',redirect:'error',signal:AbortSignal.timeout(12000),body:payload,
    keepalive:body?.action==='write'&&new TextEncoder().encode(payload).length<48000});
  if(!res.ok) throw Object.assign(Error('请求未完成'),{expired:res.status===401||res.status===409});
  return res.json();
}
function changed(key){
  window.dispatchEvent(new CustomEvent('ai-notebook',{detail:key}));
}
function offer(data){
  if(!book.active()) return;
  incoming=null;
  el('incoming').hidden=true;
  try{
    const items=parseBackup(data,revisions);
    incoming=data;
    el('incoming-text').textContent=stats(items)+'。合并到 '+account.label+'，保留访客原件。'+(data.invalid?'部分本地记录损坏，未纳入。':'');
    el('incoming').hidden=false;
    el('include-code').checked=false;
    msg('请确认这是自己的记录。');
    show();
  }catch(e){msg(e.message);}
}
function wireTransfer(){
  // Guests explicitly approve the selected data in a first-party window.
  // The two windows pin both the source and the exact destination origin.
  if(isCloud){
    el('take-local').onclick=()=>{
      transfer=window.open(host+base+'?transfer=1','_blank');
      msg('请在原站窗口确认发送。如果浏览器限制跨站窗口，请在原站导出备份，在这里点「从文件导入」。');
    };
    window.addEventListener('message',event=>{
      if(!transfer||event.origin!==host||event.source!==transfer||event.data?.type!=='ai-learning-transfer') return;
      transfer=null;
      offer(event.data.payload);
    });
  }else if(new URLSearchParams(location.search).get('transfer')==='1'){
    show();
    if(!opener){msg('浏览器隔离了窗口，请导出备份文件，再从云端版导入。');return;}
    const send=el('take-local');
    send.hidden=false;
    send.textContent='将记录发送到云端版窗口';
    send.onclick=()=>{
      opener.postMessage({type:'ai-learning-transfer',payload:book.backup()},cloud);
      msg('请回云端版确认导入。如未收到，仍可使用文件备份。');
    };
  }
  el('load-backup').onclick=()=>el('backup-file').click();
  el('backup-file').onchange=async e=>{
    const file=e.target.files[0];
    e.target.value='';
    if(!file) return;
    incoming=null;
    el('incoming').hidden=true;
    try{
      if(file.size>12*1024*1024) throw Error();
      offer(JSON.parse(await file.text()));
    }catch{msg('无法读取备份，请选择本课程导出的 JSON 文件。');}
  };
  el('skip-import').onclick=()=>{incoming=null;el('incoming').hidden=true;msg('已取消合并。');};
  el('accept-import').onclick=async()=>{
    if(!incoming||!book.active()) return;
    const items={...incoming.items};
    if(!el('include-code').checked) for(const key of Object.keys(items)) if(key.startsWith(draft)) delete items[key];
    try{
      book.import({...incoming,items});
      incoming=null;
      el('incoming').hidden=true;
      msg('已合并，原来的本机记录仍保留。');
      details();
      await book.sync();
    }catch(e){msg(e.message);}
  };
}
async function boot(){
  const initial=isCloud&&session();
  toggle.onclick=()=>{details();show();};
  if(statusButton) statusButton.onclick=toggle.onclick;
  if(isCloud){
    el('member-panel').hidden=false;
    el('guest-panel').hidden=true;
    label.textContent='登录中';
    el('sync-now').disabled=true;
    try{
      account=await request('identity');
      if(!account.id||!account.label) throw Error();
      // A login or logout may have completed in another tab while this
      // identity request was in flight. Never reactivate that old session.
      const now=session();
      if(initial!==now&&!now?.startsWith(encodeURIComponent(account.id)+':')) throw Error();
    }catch{
      el('guest-panel').hidden=false;
      el('member-panel').hidden=true;
      el('backup').hidden=true;
      el('account-title').textContent='请重新登录';
      login.textContent='重新登录';
      msg('无法确认当前账号，未读取本机缓存，请检查网络并重新登录。');
      label.textContent='请登录';
      dialog.addEventListener('cancel',event=>event.preventDefault());
      el('account').querySelector('[data-close]').hidden=true;
      show();
      return new Promise(()=>{});
    }
  }
  let storage;
  try{storage=localStorage;}catch{}
  book=new Notebook({storage,revisions,account,rpc:(action,items)=>request('sync',{action,items}),notify,change:changed});
  el('backup').onclick=()=>book.active()&&download('AI-Learning-'+new Date().toISOString().slice(0,10)+'.json',JSON.stringify(book.backup()));
  wireTransfer();
  details();
  if(!account) return book;
  const owner=encodeURIComponent(account.id)+':';
  if(!session()?.startsWith(owner)) book.set(sessionKey,owner+crypto.randomUUID());
  const stamp=session();
  book.current=()=>session()===stamp;
  el('member-name').textContent=account.label;
  el('backup-title').textContent='合并与备份';
  el('load-backup').hidden=el('take-local').hidden=false;
  for(const p of document.querySelectorAll('.lab-bottom .resources p')){
    if(p.textContent.includes('修改会保存在当前浏览器')) p.textContent=p.textContent.replace('修改会保存在当前浏览器','修改会自动同步到当前账号');
  }
  const note=document.querySelector('.quiz-end span');
  if(note) note.textContent='已启用账号同步';
  const local=document.querySelector('.local-note span');
  if(local) local.textContent='按最近一次作答统计通过数，包含已订正的题目。点右上角账号可合并本机记录、导出备份或检查同步状态。';
  const intro=new URL(location.href);
  if(intro.searchParams.has('welcome')){
    intro.searchParams.delete('welcome');
    history.replaceState(null,'',intro);
    show();
    msg('首次使用？可从这台设备导入以前的访客记录。其他设备登录同一账号即可继续。');
  }
  el('sync-now').onclick=()=>book.expired?location.assign(login.href):book.sync();
  el('leave').onclick=async e=>{
    e.preventDefault();
    if(leaving||!book.active()) return;
    leaving=true;
    try{
      if(book.busy) await book.busy;
      const synced=await book.sync();
      if(!book.active()) return;
      const {dirty,conflicts,large}=book.pending();
      const safe=synced&&!dirty.length&&!conflicts.length&&!large.length;
      if(!safe){
        const warning=book.limited?'浏览器存储受限，退出后可能丢失未同步内容。请先导出备份。仍要退出？':
          '还有未同步内容。退出后将保留此账号的本机缓存，重新登录原账号才能继续。确认退出？';
        if(!confirm(warning)||!book.active()) return;
      }
      book.expired=true;
      book.set(sessionKey,'out:'+crypto.randomUUID());
      if(safe) book.clearCache();
      book.set('ai-signout',String(Date.now()));
      document.documentElement.style.visibility='hidden';
      location.replace(el('leave').href);
    }finally{leaving=false;}
  };
  const refresh=()=>{if(document.visibilityState==='visible'&&book.active()) book.schedule(50);};
  setInterval(refresh,30000);
  window.addEventListener('online',refresh);
  window.addEventListener('focus',refresh);
  let repaint;
  window.addEventListener('storage',e=>{
    if(!e.key||e.key==='ai-signout'||e.key===sessionKey){
      if(!e.key||session()!==stamp) book.stop();
      return;
    }
    if(!book.active()||!e.key.startsWith(book.prefix)) return;
    if(e.key.startsWith(book.prefix+draft)) changed(e.key.slice(book.prefix.length));
    clearTimeout(repaint);
    repaint=setTimeout(()=>{
      if(!book.active()) return;
      changed();
      if(dialog.open) details();
    },25);
  });
  window.addEventListener('pagehide',()=>{
    document.documentElement.style.visibility='hidden';
    book.flush();
  });
  window.addEventListener('pageshow',event=>{if(event.persisted) location.reload();});
  document.addEventListener('visibilitychange',()=>{
    if(document.visibilityState==='hidden') book.flush();
    else refresh();
  });
  await book.sync();
  if(!book.active()) return new Promise(()=>{});
  return book;
}
window.courseReady=boot();
