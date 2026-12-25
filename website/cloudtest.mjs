// No external credentials or cloud requests. Use the production handler with
// a temporary SQLite database and an isolated, simulated host identity per browser.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {DatabaseSync} from 'node:sqlite';
import {chromium} from 'playwright';
import {preview} from './preview.mjs';
import {base} from './course.mjs';
import {cloudOrigin as cloud} from './login.mjs';
import {handle} from './cloud/service.mjs';
import {Notebook} from './sync-store.js';
import {exercise,draft,reading,mergeProgress,progress,recordAttempt} from './progress-data.js';
import {syllabus} from './cloud/catalog.mjs';

const db=new DatabaseSync(':memory:');
db.exec(fs.readFileSync('cloud/schema.sql','utf8'));
const D1={
  prepare(sql){
    const stmt=db.prepare(sql);
    return {bind:(...args)=>({all:()=>({results:stmt.all(...args)})})};
  },
  batch(queries){
    db.exec('BEGIN');
    try{const rows=queries.map(q=>q.all()); db.exec('COMMIT');return rows;}
    catch(e){db.exec('ROLLBACK');throw e;}
  }
};
const alice={id:'test-alice',label:'alice@example.test'};
const bob={id:'test-bob',label:'bob@example.test'};
const api=(data,user=alice,headers={})=>handle(new Request(cloud+'/api/sync',{method:'POST',
  headers:{Origin:cloud,'Content-Type':'application/json','X-Course':'1','X-Learning-Account':user?.id||'',...headers},
  body:JSON.stringify(data)}),D1,user);
const list={action:'list'};
const write=(name,value,version=0)=>({action:'write',items:[{name,value,version}]});
assert.equal((await api(list,null)).status,401);
assert.equal((await api(list,bob,{'X-Learning-Account':alice.id})).status,409);
for(const visitor of [null,bob]){
  const body=JSON.stringify(write(draft+'01/02','stale'));
  const req=new Request(cloud+'/api/sync',{method:'POST',headers:{
    Origin:cloud,'X-Course':'1','X-Learning-Account':alice.id,'content-type':'application/json',
    'content-length':String(Buffer.byteLength(body))
  },body});
  assert.equal((await handle(req,D1,visitor)).status,visitor?409:401);
  assert(req.bodyUsed);
}
assert.deepEqual(await (await api(list)).json(),[]);
assert.equal((await api(list,alice,{Origin:'https://other.example'})).status,403);
assert.equal((await api(write('invalid','test'))).status,400);
assert.equal((await api(write(draft+'01/01','x'.repeat(192*1024+1)))).status,422);
const key=draft+'01/01';
const results=await Promise.all([api(write(key,'first')),api(write(key,'second'))]);
const outcomes=await Promise.all(results.map(r=>r.json()));
assert.equal(outcomes.flat().filter(r=>r.conflict).length,1);
assert.deepEqual(await (await api(list,bob)).json(),[]);
assert.deepEqual(await (await api({action:'read',items:[{name:key}]},bob)).json(),[]);
db.exec('DELETE FROM learning_records');
const revisions=new Map(syllabus);
const rev=revisions.get('01/01');
const before={rev,choice:0,passed:false,attempts:8,errors:3,offset:0,visited:100,ran:42};
const old=progress(before,rev,crypto.randomUUID());
const a=structuredClone(old),b=structuredClone(old);
recordAttempt(a,crypto.randomUUID(),0,0,false,125);
recordAttempt(b,crypto.randomUUID(),2,0,true,155);
a.visited=180;
const merged=mergeProgress(a,b);
assert.deepEqual(merged,mergeProgress(b,a));
assert.deepEqual(merged,mergeProgress(merged,old));
assert.equal(merged.attempts,10);
assert.equal(merged.errors,4);
assert.equal(merged.passed,true);
assert.equal(merged.visited,180);

function client(){
  const mem=new Map();
  const storage={getItem:k=>mem.get(k)??null,setItem:(k,v)=>mem.set(k,v),removeItem:k=>mem.delete(k)};
  const rpc=async(action,items)=>{
    const r=await api({action,items});
    assert.equal(r.status,200);
    return r.json();
  };
  const obj=new Notebook({storage,revisions,account:alice,rpc});
  obj.schedule=()=>{};
  return obj;
}
const c=client(),d=client();
c.edit('01/01','first');
assert(await c.sync());
assert(await d.sync());
d.edit('01/01','tablet');
c.edit('01/01','desktop');
assert(await c.sync());
assert(!await d.sync());
assert.equal(d.entry(key).conflict.value,'desktop');
assert.equal(d.code('01/01'),'tablet');
d.resolve(key,false,d.entry(key));
assert(await d.sync());
assert(await c.sync());
assert.equal(c.code('01/01'),'tablet');
d.edit('01/01','');
assert(await d.sync());assert(await c.sync());
assert.equal(c.code('01/01'),'');
c.edit('01/01',null);
assert(await c.sync());assert(await d.sync());
assert.equal(d.code('01/01'),null);
const q=client();
const query=q.rpc;
q.rpc=async(action,items)=>{
  if(action==='write'&&items[0].value==='slow') q.edit('01/02','typed later');
  return query(action,items);
};
q.edit('01/02','slow');
assert(await q.sync());assert(await d.sync());
assert.equal(d.code('01/02'),'typed later');
assert(await c.sync());
for(const id of revisions.keys()){
  const r=c.result(id);r.visited=123;
  c.answer(r,2,0,true);c.mark(id,r);
  c.edit(id,'print("'+id+'")');
}
c.visit('18','s-2');
assert(await c.sync());assert(await d.sync());
for(const id of revisions.keys()){
  assert.equal(d.result(id).attempts,1);
  assert.equal(d.code(id),'print("'+id+'")');
}
assert.equal(d.place.section,'s-2');
db.exec('DELETE FROM learning_records');
console.log('数据库权限、版本竞争、重试去重、重置、132 题记录与草稿批量同步通过');

// A failed import must not silently mutate the earlier keys in the file.
const source=crypto.randomUUID();
const left=client(),right=client();
left.edit('01/01','desktop');
right.edit('01/01','phone');
assert(await left.sync());assert(!await right.sync());
const held=right.entry(key);
assert.throws(()=>right.import({format:'ai-learning-1',source,items:{
  [draft+'01/02']:'unexpected',[key]:'third version'
}}),/冲突/);
assert.equal(right.code('01/02'),undefined);
right.import({format:'ai-learning-1',source,items:{[key]:'desktop'}});
assert.deepEqual(right.entry(key),held);
right.edit('01/01','changed while comparing');
assert.throws(()=>right.resolve(key,true,held),/版本/);
right.resolve(key,true,right.entry(key));
assert.equal(right.code('01/01'),'desktop');
assert(await right.sync());

// Uploaded snapshots may arrive late or in reverse order.
const slow=client(), call=slow.rpc;
slow.rpc=async(action,items)=>{
  const result=await call(action,items);
  if(action==='read'){slow.stop();slow.clearCache();}
  return result;
};
assert(!await slow.sync());
slow.edit('01/01','must not return');
assert.equal(slow.get(slow.prefix+key),null);
const leaving=client();
leaving.rpc=async(action,items)=>{
  const result=await call(action,items);
  if(action==='write'){leaving.stop();leaving.clearCache();}
  return result;
};
leaving.edit('01/02','final save');
leaving.flush();
assert(!await leaving.busy);
assert.equal(leaving.get(leaving.prefix+draft+'01/02'),null);
const mixed=client();
mixed.visit('01','not-a-section');
assert.equal(mixed.place.section,'');
mixed.edit('01/03','x'.repeat(192*1024+1));
mixed.flush();
assert(!await mixed.sync());
assert.deepEqual(mixed.pending().large,[draft+'01/03']);
mixed.edit('01/03','within limit');
let lostResponse=true;
mixed.rpc=async(action,items)=>{
  const result=await call(action,items);
  if(action==='write'&&lostResponse){
    lostResponse=false;
    throw Error('response lost after commit');
  }
  return result;
};
assert(!await mixed.sync());
assert(await mixed.sync());
assert.equal(mixed.entry(draft+'01/03').version,1);
mixed.edit('01/03','first key');
mixed.rpc=async(action,items)=>{
  if(action==='write') mixed.edit('01/04','new key');
  return call(action,items);
};
assert(await mixed.sync());
assert.equal(mixed.pending().dirty.length,0);
assert(await right.sync());
assert.equal(right.code('01/04'),'new key');

for(const phoneFirst of [true,false]){
  const phone=client(),pc=client(),id=phoneFirst?'01/05':'01/06';
  const r=pc.result(id);
  recordAttempt(r,pc.device,0,0,false,1000);pc.mark(id,r);
  assert(await pc.sync());assert(await phone.sync());
  const attempt=(device,ok,at)=>{
    const x=device.result(id);recordAttempt(x,device.device,ok?2:0,0,ok,at);device.mark(id,x);
  };
  attempt(phone,true,3000);
  attempt(pc,false,2000);
  const order=phoneFirst?[phone,pc]:[pc,phone];
  for(const device of [...order,...order]) assert(await device.sync());
  assert.deepEqual(phone.result(id),pc.result(id));
  const {attempts,errors,passed}=phone.result(id);
  assert.deepEqual({attempts,errors,passed},{attempts:3,errors:2,passed:true});
}
// Re-login on the same machine before the first read succeeds. Reusing a
// device counter that was cleared on logout would swallow the next attempt.
const fresh=client();
const attemptId='01/07';
const firstAttempt=fresh.result(attemptId);
fresh.answer(firstAttempt,0,0,false);fresh.mark(attemptId,firstAttempt);
assert(await fresh.sync());
fresh.clearCache();
const again=new Notebook({storage:fresh.storage,revisions,account:alice,rpc:fresh.rpc});
again.schedule=()=>{};
const newAnswer=again.result(attemptId);
again.answer(newAnswer,2,0,true);again.mark(attemptId,newAnswer);
assert(await again.sync());
assert.equal(again.result(attemptId).attempts,2);
console.log('导入预检、退出时迟到的读写、超限草稿、丢失回执、正反序离线订正通过');
db.exec('DELETE FROM learning_records');

const server=await preview();
const local='http://127.0.0.1:'+server.address().port;
const origin='https://bryce-come.github.io';
const browser=await chromium.launch();
const issues=[];
async function device(mobile,user=alice){
  const context=await browser.newContext({isMobile:mobile,hasTouch:mobile,
    viewport:{width:mobile?375:1366,height:820},locale:'zh-CN'});
  const state={user,offline:false};
  context.on('page',p=>{
    p.setDefaultTimeout(15000);
    p.on('pageerror',e=>issues.push(p.url()+' '+(e.stack||e.message)));
  });
  await context.route('**/*',async route=>{
    const req=route.request(),u=new URL(req.url());
    if(u.origin===cloud&&u.pathname.startsWith('/api/')){
      if(state.offline) return route.abort();
      const result=await handle(new Request(u,{method:req.method(),body:req.postData()??undefined,headers:req.headers()}),D1,state.user);
      return route.fulfill({status:result.status,headers:Object.fromEntries(result.headers),body:await result.text()});
    }
    if(u.origin===cloud&&u.pathname==='/signin-with-chatgpt'){
      // Only emulate the identity provider boundary. Exercise the real links
      // and welcome dialog, without ever sending test data to a live site.
      const target=new URL(u.searchParams.get('return_to'),cloud);
      assert.equal(target.origin,cloud);
      assert.equal(target.searchParams.get('welcome'),'1');
      state.user=user;
      return route.fulfill({contentType:'text/html',body:'<script>location.replace('+JSON.stringify(target.href)+')</script>'});
    }
    if(u.origin===cloud&&u.pathname==='/signout-with-chatgpt'){
      assert.equal(u.searchParams.get('return_to'),'/offline');
      state.user=null;
      return route.fulfill({contentType:'text/html',body:'<script>location.replace("'+origin+base+'")</script>'});
    }
    if([cloud,origin].includes(u.origin)&&u.pathname.startsWith(base)){
      const response=await route.fetch({url:local+u.pathname+u.search});
      return route.fulfill({response});
    }
    issues.push(u.href);
    return route.abort();
  });
  const page=await context.newPage();
  return {page,state};
}
async function ready(page,route='progress/'){
  await page.goto(cloud+base+route);
  await page.waitForSelector('#account-toggle[data-sync]:not([data-sync=expired])',{state:'attached'});
  await page.evaluate(async()=>{await window.courseReady;});
  if(route.startsWith('run/')) await page.waitForSelector('#run:enabled');
}
async function sync(page){
  const status=await page.evaluate(async()=>{const book=await window.courseReady;return [await book.sync(),document.querySelector('#sync-message').textContent];});
  assert.equal(status[0],true,status[1]);
}
async function code(page,text){
  await page.click('.cm-content');
  await page.keyboard.press('Control+a');
  await page.keyboard.insertText(text);
}
try{
  const {page:p,state}=await device(false);
  const {page:phone,state:mobile}=await device(true);
  state.user=null;
  await p.goto(origin+base+'progress/');
  await p.evaluate(({before,exercise,key})=>{
    localStorage.setItem('ai-lesson','03');
    localStorage.setItem(exercise+'01/01',JSON.stringify(before));
    localStorage.setItem(key,'print("legacy")');
  },{before,exercise,key});
  await p.click('#account-toggle');
  assert((await p.getAttribute('#join','href')).startsWith(cloud+'/signin-with-chatgpt?return_to='));
  const download=p.waitForEvent('download');
  await p.click('#backup');
  const backupPath=await (await download).path();
  assert.equal(JSON.parse(fs.readFileSync(backupPath,'utf8')).items[key],'print("legacy")');
  await p.click('#join');
  await p.waitForURL(cloud+base+'progress/');
  await p.waitForSelector('#account[open]');
  assert.equal(await p.textContent('#member-name'),alice.label);
  assert.equal(await p.textContent('#answered'),'0');
  const popup=p.waitForEvent('popup');
  await p.click('#take-local');
  const from=await popup;
  await from.click('#take-local');
  await p.waitForSelector('#incoming:visible');
  assert(!await p.isChecked('#include-code'));
  await p.click('#accept-import');
  await sync(p);
  assert.equal(await p.evaluate(async()=>(await window.courseReady).code('01/01')),undefined);
  await p.setInputFiles('#backup-file',backupPath);
  await p.check('#include-code');
  await p.click('#accept-import');
  await sync(p);
  assert.equal(await from.evaluate(k=>localStorage.getItem(k),key),'print("legacy")');
  await from.close();
  await p.setInputFiles('#backup-file',backupPath);
  await p.click('#accept-import');
  await sync(p);
  await p.click('#account [data-close]');
  assert.equal(await p.textContent('#answered'),'1');
  await ready(phone);
  assert.equal(await phone.textContent('#filter-mistakes span'),'1');
  assert.match(await phone.getAttribute('#recent-lesson','href'),/lesson\/03/);
  await phone.tap('#filter-mistakes');
  await phone.tap('#start-review');
  await phone.waitForSelector('#run:enabled');
  assert.match(await phone.textContent('.cm-content'),/legacy/);
  await phone.tap('#run');
  await phone.waitForFunction(()=>['运行完成','运行失败'].includes(document.getElementById('status').textContent),null,{timeout:180000});
  assert.equal(await phone.textContent('#status'),'运行完成',await phone.textContent('#output'));
  assert.match(await phone.textContent('#output'),/legacy/);
  await phone.tap('#quiz input[value="2"]');
  await phone.tap('#grade');
  assert.match(await phone.textContent('#quiz-count'),/已答 9 次/);
  await sync(phone);
  await sync(p);
  assert.equal(await p.textContent('#filter-fixed span'),'1');
  assert.equal(await p.textContent('#executed'),'1');
  await ready(p,'run/01/01/');
  assert.doesNotMatch(await p.textContent('#output'),/legacy/);
  await code(p,'print("on desktop")');
  await sync(p);await sync(phone);
  assert.match(await phone.textContent('.cm-content'),/on desktop/);
  assert.equal(await p.textContent('#saved'),'已同步到云端');
  assert.equal(await phone.textContent('#status'),'代码已修改');
  state.offline=true;
  await code(p,'print("offline edit")');
  assert.equal(await p.evaluate(async()=>await (await window.courseReady).sync()),false);
  await code(phone,'print("phone edit")');
  await sync(phone);
  state.offline=false;
  await p.click('#account-toggle');
  await p.click('#sync-now');
  await p.waitForSelector('#conflicts pre');
  assert.match(await p.textContent('#conflicts'),/offline edit/);
  assert.match(await p.textContent('#conflicts'),/phone edit/);
  assert.match(await p.textContent('#saved'),/比较版本/);
  const versions=[];
  for(const caption of ['当前','云端']){
    const file=p.waitForEvent('download');
    await p.getByRole('button',{name:'下载'+caption+'版'}).click();
    versions.push(fs.readFileSync(await (await file).path(),'utf8'));
  }
  assert.deepEqual(versions,['print("offline edit")','print("phone edit")']);
  p.once('dialog',modal=>modal.accept());
  await p.locator('#conflicts button').first().click();
  await sync(p);await sync(phone);
  assert.match(await phone.textContent('.cm-content'),/offline edit/);
  await p.click('#account [data-close]');
  await ready(p,'lesson/18/#s-2');
  await sync(p);
  await ready(phone,'');
  assert.match(await phone.getAttribute('[data-start]','href'),/lesson\/18\/#s-2/);
  state.user=bob;
  assert.equal(await p.evaluate(async()=>await (await window.courseReady).sync()),false);
  await ready(p);
  assert.equal(await p.textContent('#answered'),'0');
  assert.equal(await p.evaluate(async()=>(await window.courseReady).code('01/01')),undefined);
  await p.click('#account-toggle');await p.click('#leave');
  await p.waitForURL(origin+base);
  assert.equal(await p.evaluate(k=>localStorage.getItem(k),key),'print("legacy")');
  // A grade on the phone must not take over a half-finished attempt on PC.
  state.user=alice;
  await ready(p,'run/01/01/?review=all#quiz');
  await ready(phone,'run/01/01/?review=all#quiz');
  await p.click('#quiz input[value="2"]');
  await phone.tap('#quiz input[value="0"]');await phone.tap('#grade');
  await sync(phone);await sync(p);
  assert(await p.isChecked('#quiz input[value="2"]'));
  assert(await p.isEnabled('#grade'));
  assert(!await p.isVisible('#feedback'));
  await p.click('#grade');await sync(p);await sync(phone);
  assert.match(await phone.textContent('#quiz-count'),/已订正 · 已答 11 次，答错 4 次/);

  // Both devices start from the same snapshot. Submit offline then reconnect together.
  await p.click('#retry');await phone.tap('#retry');
  state.offline=mobile.offline=true;
  await p.click('#quiz input[value="0"]');await p.click('#grade');
  await phone.tap('#quiz input[value="2"]');await phone.tap('#grade');
  await Promise.all([p,phone].map(async page=>assert.equal(await page.evaluate(async()=>await (await window.courseReady).sync()),false)));
  state.offline=mobile.offline=false;
  await Promise.all([sync(p),sync(phone)]);
  await sync(phone);await sync(p);
  for(const device of [p,phone]) assert.match(await device.textContent('#quiz-count'),/已订正 · 已答 13 次，答错 5 次/);
  await ready(p);
  assert.equal(await p.textContent('#filter-mistakes span'),'0');
  assert.equal(await p.textContent('#filter-fixed span'),'1');

  // An unsynced local draft survives a cancelled logout and a confirmed offline logout.
  await ready(p,'run/01/01/');
  state.offline=true;
  await code(p,'print("unsent Alice")');
  await p.click('#account-toggle');
  const cancel=p.waitForEvent('dialog').then(async modal=>{
    assert.match(modal.message(),/未同步/);
    await modal.dismiss();
  });
  await Promise.all([cancel,p.click('#leave')]);
  await p.waitForSelector('#account[open]');
  assert.match(await p.textContent('.cm-content'),/unsent Alice/);
  await Promise.all([p.waitForEvent('dialog').then(modal=>modal.accept()),p.click('#leave')]);
  await p.waitForURL(origin+base);
  state.offline=false;
  state.user=bob;
  await ready(p);
  assert.equal(await p.textContent('#answered'),'0');
  assert.equal(await p.textContent('#filter-mistakes span'),'0');
  assert(!await p.isVisible('#recent-lesson'));
  await ready(p,'run/01/01/#quiz');
  assert.doesNotMatch(await p.textContent('.cm-content'),/Alice|legacy|offline edit/);
  await p.click('#quiz input[value="0"]');await p.click('#grade');
  await code(p,'print("Bob only")');await sync(p);
  const stale=await p.context().newPage();
  await ready(stale,'run/01/01/');
  assert.match(await stale.textContent('.cm-content'),/Bob only/);
  await stale.click('#account-toggle');
  state.user=alice;
  await ready(p,'run/01/01/');
  await stale.waitForSelector('#account-toggle[data-sync=expired]',{state:'attached'});
  for(const selector of ['.cm-content','#backup','#leave','#conflicts pre','#record-stats']){
    assert(!await stale.isVisible(selector),selector);
  }
  assert(!await stale.evaluate(async()=>await (await window.courseReady).sync()));
  await stale.close();
  assert.match(await p.textContent('.cm-content'),/unsent Alice/);
  assert.match(await p.textContent('#quiz-count'),/已答 13 次/);
  await sync(p);await sync(phone);
  assert.match(await phone.textContent('.cm-content'),/unsent Alice/);
  await p.click('#account-toggle');
  await p.click('#leave');await p.waitForURL(origin+base);
  assert.equal(await p.evaluate(k=>localStorage.getItem(k),key),'print("legacy")');
  state.user=bob;
  await ready(p,'run/01/01/');
  assert.match(await p.textContent('.cm-content'),/Bob only/);
  assert.match(await p.textContent('#quiz-count'),/待复习 · 已答 1 次/);
  assert.equal(await p.evaluate(id=>Object.keys(localStorage).filter(k=>k.startsWith('ai-member-v1:'+encodeURIComponent(id)+':')).length,alice.id),0);
  console.log('并发作答、保留未交选项、离线退出与恢复、同浏览器旧窗口和双账号互不串档通过');
  // Expiry while a draft is pending must close all export paths. Recheck
  // that a failed identity request never renders cached member records.
  state.user=null;
  await code(p,'print("Bob pending")');
  await p.evaluate(async()=>await (await window.courseReady).sync());
  await p.waitForSelector('#account-toggle[data-sync=expired]',{state:'attached'});
  assert(!await p.isVisible('#backup'));
  assert(!await p.isVisible('.cm-content'));
  await p.goto(cloud+base+'run/01/01/');
  await p.waitForSelector('#account[open] #join');
  assert(!await p.isVisible('#backup'));
  assert(!await p.isVisible('.cm-content'));
  await p.click('#join');
  await p.waitForSelector('#run:enabled');
  assert.equal(await p.textContent('#member-name'),alice.label);
  assert.match(await p.textContent('.cm-content'),/unsent Alice/);
  assert.doesNotMatch(await p.textContent('.cm-content'),/Bob/);
  assert.deepEqual(issues,[]);
  console.log('访客迁移、跨设备学习与订正、代码冲突、重连、切换账号及无损退出通过');
}finally{await browser.close();server.close();db.close();}
