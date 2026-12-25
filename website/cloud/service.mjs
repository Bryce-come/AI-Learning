// The hosted gateway establishes the visitor identity. No identity from JSON,
// query parameters or browser storage is ever used as an authorization grant.
import {draft,exercise,reading,maxCodeBytes,cleanValue} from '../progress-data.js';
import {syllabus} from './catalog.mjs';
const revisions=new Map(syllabus);
const bytes=s=>new TextEncoder().encode(s).length;
const privateHeaders={'cache-control':'private, no-store','x-content-type-options':'nosniff','referrer-policy':'no-referrer'};
const json=(status,data)=>Response.json(data,{status,headers:privateHeaders});
const validKey=k=>typeof k==='string'&&(k===reading||
  [draft,exercise].some(p=>k.startsWith(p)&&revisions.has(k.slice(p.length))));
const validVersion=n=>Number.isSafeInteger(n)&&n>=0;
const valueLimit=256*1024;
const max=1024*1024;
// The local Worker can stall the next login on a reused connection if a
// rejected POST still has an unread body. Discard bounded uploads without
// parsing them or consulting the database.
async function rejectSession(request,status,error){
  const size=Number(request.headers.get('content-length'));
  if(request.body&&size>0&&size<=max) await request.arrayBuffer();
  return json(status,{error});
}
function validValue(key,value){
  if(key.startsWith(draft)) return value===null||typeof value==='string'&&bytes(value)<=maxCodeBytes;
  if(!value||typeof value!=='object'||Array.isArray(value)||bytes(JSON.stringify(value))>valueLimit) return false;
  const clean=cleanValue(key,value,revisions);
  return clean&&Object.keys(clean).length===Object.keys(value).length&&Object.keys(clean).every(k=>
    Object.hasOwn(value,k)&&JSON.stringify(clean[k])===JSON.stringify(value[k]));
}
const upsert=`INSERT INTO learning_records(owner,name,version,value)
    SELECT ?,?,1,? WHERE ?=0 OR EXISTS(SELECT 1 FROM learning_records WHERE owner=? AND name=? AND version=?)
    ON CONFLICT(owner,name) DO UPDATE SET value=excluded.value,version=learning_records.version+1
    WHERE learning_records.version=?
    RETURNING name,version`;
export async function handle(request,db,visitor){
  const url=new URL(request.url);
  if(!visitor?.id) return rejectSession(request,401,'sign_in');
  if(request.headers.get('X-Course')!=='1'||request.headers.get('Sec-Fetch-Site')==='cross-site') return json(403,{error:'origin'});
  if(request.method==='GET'&&url.pathname==='/api/identity'){
    return json(200,{id:visitor.id,label:visitor.label});
  }
  if(request.method!=='POST'||url.pathname!=='/api/sync') return json(405,{error:'method'});
  if(request.headers.get('origin')!==url.origin||request.headers.get('content-type')!=='application/json') return json(403,{error:'origin'});
  // A previous tab may still be open after another person signs in.
  const owner=visitor.id;
  if(request.headers.get('X-Learning-Account')!==owner) return rejectSession(request,409,'changed_account');
  if(Number(request.headers.get('content-length'))>max) return json(413,{error:'size'});
  const raw=await request.text();
  if(bytes(raw)>max) return json(413,{error:'size'});
  let body;
  try{body=JSON.parse(raw);}catch{return json(400,{error:'json'});}
  if(body?.action==='list'){
    const data=await db.prepare('SELECT name,version FROM learning_records WHERE owner=?').bind(owner).all();
    return json(200,data.results);
  }
  const items=body?.items;
  if(!Array.isArray(items)||!items.length||items.length>16||!items.every(x=>validKey(x?.name))||
     new Set(items.map(x=>x.name)).size!==items.length) return json(400,{error:'keys'});
  if(body.action==='read'){
    const data=await db.prepare('SELECT name,value,version FROM learning_records WHERE owner=? AND name IN ('+
      items.map(()=>'?').join(',')+')').bind(owner,...items.map(x=>x.name)).all();
    return json(200,data.results.map(row=>({...row,value:JSON.parse(row.value)})));
  }
  if(body.action!=='write'||!items.every(x=>validVersion(x.version)&&validValue(x.name,x.value))) return json(422,{error:'record'});
  // A stale edit cannot overwrite a newer version, even when two writers race.
  const rows=await db.batch(items.map(({name,value,version})=>
    db.prepare(upsert).bind(owner,name,JSON.stringify(value),version,owner,name,version,version)));
  return json(200,rows.map((row,i)=>row.results[0]??{name:items[i].name,conflict:true}));
}
