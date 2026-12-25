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
    p.setDefaultTimeout(8000);
    p.on('pageerror',e=>issues.push(p.url()+' '+(e.stack||e.message)));
  });
  await context.route('**/*',async route=>{
    const req=route.request(),u=new URL(req.url());
    if(u.origin===cloud&&u.pathname.startsWith('/api/')){
      if(state.offline) return route.abort();
      const result=await handle(new Request(u,{method:req.method(),body:req.postData()??undefined,headers:req.headers()}),D1,state.user);
      return route.fulfill({status:result.status,headers:Object.fromEntries(result.headers),body:await result.text()});
    }
    if(u.origin===cloud&&u.pathname==='/signout-with-chatgpt') return route.fulfill({contentType:'text/html',body:'<script>location.replace("'+origin+base+'")</script>'});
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
  const {page:phone}=await device(true);
  await p.goto(origin+base);
  await p.evaluate(({before,exercise,key})=>{
    localStorage.setItem('ai-lesson','03');
    localStorage.setItem(exercise+'01/01',JSON.stringify(before));
    localStorage.setItem(key,'print("legacy")');
  },{before,exercise,key});
  await p.click('#account-toggle');
  assert((await p.getAttribute('#join','href')).startsWith(cloud+'/signin-with-chatgpt?return_to='));
  const saved=await p.evaluate(async()=>(await window.courseReady).backup());
  await ready(p);
  await p.click('#account-toggle');
  const popup=p.waitForEvent('popup');
  await p.click('#take-local');
  const from=await popup;
  await from.click('#take-local');
  await p.waitForSelector('#incoming:visible');
  await p.check('#include-code');
  await p.click('#accept-import');
  await sync(p);
  assert.equal(await from.evaluate(k=>localStorage.getItem(k),key),'print("legacy")');
  await from.close();
  await p.setInputFiles('#backup-file',{name:'again.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(saved))});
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
  await phone.tap('#quiz input[value="2"]');
  await phone.tap('#grade');
  assert.match(await phone.textContent('#quiz-count'),/已答 9 次/);
  await sync(phone);
  await sync(p);
  assert.equal(await p.textContent('#filter-fixed span'),'1');
  await ready(p,'run/01/01/');
  await code(p,'print("on desktop")');
  await sync(p);await sync(phone);
  assert.match(await phone.textContent('.cm-content'),/on desktop/);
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
  assert.deepEqual(issues,[]);
  console.log('访客迁移、跨设备学习与订正、代码冲突、重连、切换账号及无损退出通过');
}finally{await browser.close();server.close();db.close();}
