import {exercise,draft,reading,exportGuest,parseBackup,bookmark,progress,recordAttempt,
  maxCodeBytes,mergeProgress,cleanValue,equal,newer,reconcile} from './progress-data.js';

const token=()=>crypto.randomUUID();
const delay=ms=>new Promise(done=>setTimeout(done,ms));
const parse=s=>{try{return JSON.parse(s);}catch{return undefined;}};
const bytes=value=>new TextEncoder().encode(JSON.stringify(value)).length;
export class Notebook {
  constructor({storage,revisions,account=null,rpc,notify=()=>{},change=()=>{}}){
    Object.assign(this,{storage,revisions,account,rpc,notify,change});
    this.prefix=account?'ai-member-v1:'+encodeURIComponent(account.id)+':':'';
    this.keys=[reading,...[...revisions.keys()].flatMap(id=>[exercise+id,draft+id])];
    this.memory=new Map();
    // A clean logout can be followed by a login whose first pull fails.
    // Do not reuse old counter positions then, or the next attempt can vanish.
    this.deviceKey=account?this.prefix+'device':'ai-device-v1';
    this.device=this.get(this.deviceKey);
    if(!this.device||!/^[0-9a-f-]{36}$/.test(this.device)){
      this.device=token();
      this.set(this.deviceKey,this.device);
    }
  }
  // Check the shared session both before and after I/O. A late response from
  // a closed session must never rebuild its cache or acknowledge another edit.
  active(){
    if(!this.expired&&this.current&&!this.current()) this.stop();
    return !this.expired;
  }
  stop(){
    if(this.expired) return;
    this.expired=true;
    clearTimeout(this.timer);
    this.notify('expired');
  }
  async send(action,items){
    if(!this.active()) throw Error('登录已过期');
    const result=await this.rpc(action,items);
    if(!this.active()) throw Error('登录已过期');
    return result;
  }
  get(key){
    if(this.memory.has(key)) return this.memory.get(key);
    try{return this.storage.getItem(key);}
    catch{this.limited=true;return null;}
  }
  set(key,raw){
    try{
      if(raw===null) this.storage.removeItem(key);
      else this.storage.setItem(key,raw);
      this.memory.delete(key);
    }catch{
      this.memory.set(key,raw);
      this.limited=true;
      this.notify('limited');
    }
  }
  entry(key){
    if(!this.active()) return {version:0};
    const raw=this.get(this.prefix+key);
    if(this.account) return parse(raw)||{version:0};
    if(key===reading) return {value:bookmark(parse(raw))??bookmark({lesson:this.get('ai-lesson')})??undefined};
    const value=raw===null?undefined:key.startsWith(draft)?raw:parse(raw);
    return {value};
  }
  save(key,row){
    if(this.active()) this.set(this.prefix+key,JSON.stringify(row));
  }
  put(key,value){
    if(!this.active()) return;
    const row=this.entry(key);
    if(equal(row.value,value)) return;
    if(this.account){
      if(key.startsWith(draft)&&!row.dirty&&!row.conflict&&row.value===undefined&&value===null) return;
      this.save(key,{...row,value,dirty:true});
      this.notify('pending');
      this.schedule(key.startsWith(draft)?800:150);
    }else{
      this.set(key,key.startsWith(draft)?value:JSON.stringify(value));
      if(key===reading) this.set('ai-lesson',value.lesson);
    }
  }
  result(id){
    return progress(this.entry(exercise+id).value,this.revisions.get(id),this.device);
  }
  answer(r,choice,offset,passed){recordAttempt(r,this.device,choice,offset,passed);}
  mark(id,r){this.put(exercise+id,r);}
  get place(){return bookmark(this.entry(reading).value);}
  visit(lesson,section=''){
    const next=bookmark({lesson,section,at:Date.now()});
    if(next) this.put(reading,next);
  }
  code(id){return this.entry(draft+id).value;}
  edit(id,value){this.put(draft+id,value);}
  backup(){
    if(!this.account) return exportGuest(key=>this.get(key),this.revisions,this.device);
    const items={};
    for(const key of this.keys){
      const row=this.entry(key);
      if(row.value!==undefined) items[key]=row.value;
    }
    return {format:'ai-learning-1',source:this.device,items};
  }
  import(data){
    if(!this.account||!this.active()) throw Error('请先登录');
    const items=parseBackup(data,this.revisions);
    // Check the entire backup before applying even the first record.
    for(const [key,value] of Object.entries(items)){
      const row=this.entry(key);
      if(row.conflict&&!equal(value,row.value)&&!equal(value,row.conflict.value)){
        throw Error('请先解决已有的代码冲突，再导入备份。本次没有合并任何记录。');
      }
    }
    for(const [key,value] of Object.entries(items)){
      const row=this.entry(key);
      if(equal(row.value,value)) continue;
      if(key.startsWith(exercise)){
        this.put(key,mergeProgress(this.result(key.slice(exercise.length)),value));
      }else if(key===reading) this.put(key,newer(this.place,value));
      else if(row.value===undefined) this.put(key,value);
      else if(!row.conflict){
        this.save(key,{...row,conflict:{value,imported:true}});
      }
    }
    this.change();
    this.schedule(0);
  }
  resolve(key,preferOther,expected){
    const row=this.entry(key);
    if(!row.conflict||!equal(row,expected)) throw Error('版本已变化，请重新比较两份代码。');
    const other=row.conflict;
    const value=preferOther?other.value:row.value;
    const dirty=other.imported?preferOther||!!row.dirty:!preferOther;
    this.save(key,{version:row.version,value,dirty});
    this.change(key);
    this.schedule(0);
  }
  pending(){
    const dirty=[],conflicts=[],large=[];
    for(const name of this.keys){
      const row=this.entry(name);
      if(row.conflict) conflicts.push(name);
      else if(row.dirty){
        if(name.startsWith(draft)&&row.value!==null&&new TextEncoder().encode(row.value).length>maxCodeBytes) large.push(name);
        else dirty.push({name,version:row.version,value:row.value});
      }
    }
    return {dirty,conflicts,large};
  }
  receive({name,version,value:incoming}){
    if(!this.keys.includes(name)||!Number.isSafeInteger(version)) throw Error('云端记录格式异常');
    const row=this.entry(name);
    if(version<=row.version||row.conflict) return;
    const value=cleanValue(name,incoming,this.revisions,this.device);
    if(value===undefined) throw Error('无法读取云端记录');
    const merged=reconcile(name,row.value,value,row.dirty?undefined:row.value);
    if(merged.conflict) this.save(name,{...row,version,conflict:{value}});
    else this.save(name,{version,value:merged.value,dirty:!equal(merged.value,value)});
    return true;
  }
  async pull(){
    const index=await this.send('list');
    const updates=index.filter(({name,version})=>{
      if(!this.keys.includes(name)) return false;
      const row=this.entry(name);
      return !row.conflict&&row.version<version;
    });
    const changed=[];
    try{
      for(let i=0;i<updates.length;i+=12){
        const batch=await this.send('read',updates.slice(i,i+12));
        for(const item of batch) if(this.receive(item)) changed.push(item.name);
      }
    }finally{
      // Render the progress grid once even on the first full-device restore.
      if(changed.length&&this.active()) this.change(changed.length===1?changed[0]:undefined);
    }
  }
  async push(){
    const queue=this.pending().dirty;
    let retry=false;
    while(queue.length){
      const batch=[];
      let size=0;
      while(queue.length&&batch.length<12){
        const next=bytes(queue[0]);
        if(size+next>950000) break;
        size+=next;
        batch.push(queue.shift());
      }
      if(!batch.length) throw Error('单份记录过大，请先导出备份。');
      const result=await this.send('write',batch);
      if(result.length!==batch.length) throw Error('同步时连接中断');
      for(const [i,ack] of result.entries()){
        const sent=batch[i];
        if(ack.conflict){retry=true;continue;}
        if(ack.name!==sent.name||ack.version!==sent.version+1) throw Error('同步版本异常');
        const row=this.entry(sent.name);
        if(row.version!==sent.version) continue;
        // Edits typed while a request was in flight remain pending.
        const dirty=!equal(row.value,sent.value);
        this.save(sent.name,{...row,version:ack.version,dirty});
        if(dirty) retry=true;
      }
    }
    return retry||this.pending().dirty.length>0;
  }
  schedule(ms=0){
    if(!this.account||this.expired) return;
    clearTimeout(this.timer);
    this.timer=setTimeout(()=>this.sync(),ms);
  }
  report(){
    if(!this.active()) return false;
    const {dirty,conflicts,large}=this.pending();
    if(dirty.length) this.schedule(900);
    this.notify(conflicts.length?'conflict':large.length?'large':dirty.length?'pending':this.limited?'limited':'ok');
    return !dirty.length&&!conflicts.length&&!large.length;
  }
  failed(error){
    if(error.expired) this.stop();
    else if(this.active()) this.notify('offline');
    return false;
  }
  flush(){
    if(!this.account||this.busy||!this.active()||!this.pending().dirty.length) return;
    // Start a versioned write before suspension. A quick return to the tab
    // must still do a full pull, including when this write has not finished.
    clearTimeout(this.timer);
    this.flushing=true;
    this.busy=this.push().then(()=>this.report()).catch(e=>this.failed(e))
      .finally(()=>{this.busy=null;this.flushing=false;});
  }
  async sync(){
    if(this.flushing) await this.busy;
    if(!this.account||!this.active()) return false;
    if(this.busy) return this.busy;
    clearTimeout(this.timer);
    const cycle=async()=>{
      if(!this.active()) return false;
      this.notify('busy');
      for(let i=0;i<3;i++){
        await this.pull();
        if(!await this.push()) break;
        await delay(60);
      }
      return this.report();
    };
    this.busy=(globalThis.navigator?.locks?navigator.locks.request(this.prefix,cycle):cycle())
      .catch(e=>this.failed(e)).finally(()=>{this.busy=null;});
    return this.busy;
  }
  clearCache(){
    if(!this.account) return;
    for(const key of this.keys) this.set(this.prefix+key,null);
    this.set(this.deviceKey,null);
  }
}
