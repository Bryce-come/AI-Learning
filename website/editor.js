import {basicSetup,EditorView} from 'codemirror';
import {keymap} from '@codemirror/view';
import {indentWithTab} from '@codemirror/commands';
import {Compartment} from '@codemirror/state';
import {python} from '@codemirror/lang-python';
import {tags as t} from '@lezer/highlight';
import {indentUnit,HighlightStyle,syntaxHighlighting} from '@codemirror/language';
import {oneDark} from '@codemirror/theme-one-dark';

const el=id=>document.getElementById(id);
const base=document.body.dataset.base;
const id=el('main').dataset.job;
const version=new URL(import.meta.url).search;
const output=el('output'), status=el('status');
const key='ai-code-'+id;
const theme=new Compartment();
const light=syntaxHighlighting(HighlightStyle.define([
  {tag:[t.keyword,t.bool,t.null],color:'var(--keyword)'},
  {tag:[t.string,t.regexp],color:'var(--string)'},
  {tag:[t.number,t.literal],color:'var(--number)'},
  {tag:[t.function(t.variableName),t.definition(t.variableName),t.className,t.standard(t.variableName)],color:'var(--fn)'},
  {tag:t.comment,color:'var(--muted)',fontStyle:'italic'}
]));
const colors=()=>document.documentElement.dataset.mode==='dark'?oneDark:light;
let job,view,worker,timer,started,current,active=false;
function append(type,text){
  if(type==='plot'){
    const button=document.createElement('button');
    button.className='figure';
    const img=new Image();
    img.alt='运行图表 '+(output.querySelectorAll('img').length+1)+'，点击放大';
    img.src='data:image/png;base64,'+text;
    button.append(img);
    output.append(button);
    return;
  }
  let block=output.lastElementChild;
  if(!block || block.className!==type){
    block=document.createElement('pre');
    block.className=type;
    output.append(block);
  }
  block.append(document.createTextNode(text+'\n'));
}
function finish(state,terminate=false){
  if(!active) return;
  active=false;
  clearInterval(timer);
  if(terminate){worker?.terminate();worker=null;}
  status.textContent=state;
  status.dataset.state=state;
  el('stop').hidden=true;
  el('run').hidden=false;
  el('clear').disabled=false;
  el('elapsed').textContent=((performance.now()-started)/1000).toFixed(2)+' 秒（含加载）';
  if(!output.childElementCount) append('stdout',state==='运行完成'?'执行完毕。可以用 print() 查看变量。':state);
  stale();
}
function fail(message){
  append('error',message);
  finish('运行失败',true);
}
function stale(){
  if(!active && current!=null && view.state.doc.toString()!==current){
    status.textContent='代码已修改';
    status.dataset.state='';
  }
}
function run(){
  if(active || !job) return;
  active=true;
  started=performance.now();
  current=view.state.doc.toString();
  output.replaceChildren();
  status.textContent='正在启动';
  status.dataset.state='busy';
  el('elapsed').textContent='';
  el('clear').disabled=true;
  el('run').hidden=true;
  el('stop').hidden=false;
  if(innerWidth<=800) document.querySelector('.lab-output').scrollIntoView({block:'nearest'});
  timer=setInterval(()=>{
    const seconds=(performance.now()-started)/1000;
    el('elapsed').textContent=seconds.toFixed(1)+' 秒';
    if(seconds>180) fail('运行超过 3 分钟，已停止。请检查网络、循环或训练轮次。');
  },250);
  try{
    worker??=new Worker(base+'assets/worker.mjs'+version,{type:'module'});
    const instance=worker;
    worker.onerror=e=>{if(instance===worker) fail(e.message||'加载失败，请检查网络或更新浏览器后重试。');};
    worker.onmessage=({data:{type,text}})=>{
      if(instance!==worker || !active) return;
      if(type==='stage') status.textContent=text;
      else if(type==='done') finish('运行完成');
      else if(type==='error') fail(text);
      else if(['stdout','stderr','plot'].includes(type)) append(type,text);
    };
    worker.postMessage({...job,code:current});
  }catch(e){fail(e.message);}
}
function save(text){
  try{
    if(text===job.code) localStorage.removeItem(key);
    else localStorage.setItem(key,text);
    el('saved').textContent=text===job.code?'原始代码':'已保存到本机';
  }catch{el('saved').textContent='浏览器未允许保存';}
  stale();
}
async function init(){
  const response=await fetch(base+'jobs/'+id+'.json'+version);
  if(!response.ok) throw Error('无法读取实验 '+id);
  job=await response.json();
  let doc=job.code;
  try{doc=localStorage.getItem(key)??doc;}catch{}
  el('editor').replaceChildren();
  view=new EditorView({
    parent:el('editor'),doc,
    extensions:[
      python(),indentUnit.of('    '),theme.of(colors()),EditorView.lineWrapping,
      EditorView.contentAttributes.of({'aria-label':'实验代码',autocapitalize:'off',autocorrect:'off'}),
      keymap.of([{key:'Mod-Enter',run(){run();return true;}},indentWithTab]),basicSetup,
      EditorView.updateListener.of(update=>{if(update.docChanged) save(update.state.doc.toString());})
    ]
  });
  save(doc);
  new MutationObserver(()=>view.dispatch({effects:theme.reconfigure(colors())})).observe(document.documentElement,{attributes:true,attributeFilter:['data-mode']});
  el('reset').onclick=()=>{
    if(view.state.doc.toString()===job.code || !confirm('恢复本题初始代码？当前修改将被覆盖。')) return;
    view.dispatch({changes:{from:0,to:view.state.doc.length,insert:job.code},selection:{anchor:0},scrollIntoView:true});
  };
  el('run').onclick=run;
  el('stop').onclick=()=>finish('已停止',true);
  el('clear').onclick=()=>{
    output.replaceChildren();
    el('elapsed').textContent='';
    status.textContent='待运行';
    status.dataset.state='';
    el('clear').disabled=true;
    current=null;
  };
  el('run').disabled=false;
}
init().catch(e=>{
  el('saved').textContent='请刷新后重试';
  status.textContent='加载失败';
  output.replaceChildren();
  append('error',e.message);
});
