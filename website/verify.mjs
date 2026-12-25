import {cloudOrigin} from './login.mjs';
import {questions,syllabus} from './questions.mjs';
import {guides} from './guide.mjs';
import {jobs} from './labs.mjs';
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {parse} from 'parse5';
import {pages,base,parts,lessons,pad} from './course.mjs';

const dir='dist'+base;
const read=name=>fs.readFileSync(dir+name,'utf8');
const attr=(el,key)=>el.attrs?.find(a=>a.name===key)?.value;
const has=(el,name)=>attr(el,'class')?.split(/\s+/).includes(name);
const txt=el=>el.nodeName==='#text'?el.value:(el.childNodes||[]).map(txt).join('');
const tree=el=>[el,...(el.childNodes||[]).flatMap(tree)];
const docs=new Map([...pages.values()].map(p=>[p.route,p]));
const refs=[];
const anchors=new Map();
let formulas=0,images=0,programs=0;
const index=JSON.parse(read('search.json'));
assert.equal(parts.length,8);
assert.equal(lessons.length,27);
assert.equal(parts.reduce((n,p)=>n+p.count,0),132);
assert.equal(docs.size,48);
assert.equal(pages.size,docs.size);
assert.equal(new Set(index.map(r=>r.url)).size,index.length,'搜索结果地址重复');
for (const route of ['', 'labs/', 'progress/', ...docs.keys(), ...jobs.map(j=>'run/'+j.id+'/'), '404.html']) {
  const html=read(route+(route.endsWith('html')?'':'index.html'));
  assert(!/C:\\Users|E:\\培训|file:\/\/|localhost:\d+\/AI-Learning|class="katex-error"/i.test(html),route);
  const nodes=tree(parse(html)).filter(t=>t.tagName);
  const tags=name=>nodes.filter(n=>n.tagName===name);
  const classes=name=>nodes.filter(n=>has(n,name));
  assert.equal(tags('h1').length,1,route);
  const ids=nodes.map(el=>attr(el,'id')).filter(Boolean);
  assert.equal(new Set(ids).size,ids.length,route+' 重复锚点');
  anchors.set(route,new Set(ids));
  for (const node of nodes) {
    const ref=attr(node,'href')||attr(node,'src');
    if (!ref||attr(node,'rel')==='canonical') continue;
    refs.push([route,ref]);
  }
  if(route==='') assert.equal(classes('unit').length,27);
  if(route==='practice/') assert.equal(classes('answer').length,27);
  if(route==='labs/') assert.equal(classes('job-list').flatMap(el=>tree(el).filter(e=>e.tagName==='a')).length,132);
  if(['progress/','labs/'].includes(route)||route.startsWith('run/')){
    assert.equal(attr(tags('body')[0],'data-syllabus'),syllabus);
    assert(tags('script').some(el=>attr(el,'src')?.includes('assets/study.js')));
  }
  if(route===''||route.startsWith('lesson/')){
    const shortcuts=classes('chapter-practice');
    assert.equal(shortcuts.length,route===''?27:1,route);
    const allIds=shortcuts.flatMap(el=>attr(el,'data-group').split(' '));
    const expected=[...questions.values()].filter(q=>!route||q.chapter.route===route);
    assert.deepEqual(allIds,expected.map(q=>q.id));
  }
  if(route==='progress/'){
    assert.deepEqual(classes('cells').flatMap(el=>tree(el).filter(n=>n.tagName==='i').map(n=>attr(n,'data-cell'))),[...questions.keys()]);
    assert.equal(classes('study-chapter').length,27);
    assert.deepEqual(classes('topic-row').map(el=>attr(el,'data-item')),[...questions.keys()]);
    for(const row of classes('topic-row')){
      const q=questions.get(attr(row,'data-item'));
      assert(txt(row).includes(q.topic) && txt(row).includes(q.question),q.id);
    }
    for(const chapter of classes('study-chapter')){
      const items=tree(chapter).filter(el=>has(el,'topic-row'));
      assert(items.length && items.every(el=>questions.get(attr(el,'data-item')).chapter.n===attr(chapter,'data-chapter')));
    }
  }
  if(route.startsWith('run/')){
    const id=route.slice(4,-1);
    const job=jobs.find(j=>j.id===id);
    const g=guides.get(id);
    const q=questions.get(id);
    const form=nodes.find(el=>attr(el,'id')==='quiz');
    assert.equal(attr(form,'data-key'),String(q.answer),id);
    assert.deepEqual(classes('choice').map(el=>txt(tree(el).find(t=>t.tagName==='span'))),q.options,id);
    assert(txt(form).includes(q.explanation) && txt(form).includes(q.topic),id);
    assert(tree(form).some(el=>attr(el,'href')===base+q.chapter.route),id);
    const panel=name=>txt(nodes.find(n=>attr(n,'id')==='panel-'+name));
    assert(txt(classes('aim')[0]).includes(g.goal),id);
    assert(panel('steps').includes(g.task) && panel('walk').includes(g.explain),id);
    assert(panel('expect').includes(g.expect) && panel('think').includes(g.question) && panel('think').includes(g.hint),id);
    assert.equal(classes('show-line').length,2);
    assert.equal(attr(classes('lab-guide')[0],'data-focus'),g.focus);
    const snippets=classes('source-cell').map(el=>txt(tree(el).find(n=>n.tagName==='pre')));
    assert.deepEqual(snippets,job.note?[g.original,g.prelude]:[],id+' 原版对照');
    if(job.note) assert(panel('compare').includes(g.compare) && panel('compare').includes(g.observation),id);
    assert.deepEqual(JSON.parse(read('jobs/'+id+'.json')),job);
    assert.equal(txt(nodes.find(el=>attr(el,'id')==='editor')),job.code);
    for(const name of job.data) assert(fs.existsSync(dir+'files/'+job.folder+'/data/'+name),id+' '+name);
    assert(tags('a').some(el=>attr(el,'href')?.endsWith('/'+job.folder+'.ipynb#scrollTo=lab'+id.slice(-2))));
    assert(ids.includes('output') && ids.includes('run') && ids.includes('stop'),route);
  }
  if(!docs.has(route)) continue;
  const p=docs.get(route);
  if(p.kind==='实验手册'){
    const links=classes('run-link').map(el=>attr(el,'href'));
    assert.deepEqual(links,jobs.filter(j=>j.folder==='part-'+pad(p.part)).map(j=>base+'run/'+j.id+'/'));
  }
  const snippets=Array.from(p.text.matchAll(/^```\w*\n(.*?)^```/gms),m=>m[1]);
  assert.deepEqual(tags('pre').map(txt),snippets,route+' 代码有变化');
  programs+=snippets.length;
  const prose=p.text.replace(/^```\w*\n.*?^```/gms,'');
  const tokens=Array.from(prose.matchAll(/\$\$([^]*?)\$\$|\$([^\n$]+)\$/g),m=>(m[1]??m[2]).trim());
  assert.deepEqual(tags('annotation').map(n=>txt(n).trim()),tokens,route+' 公式有变化');
  assert.equal(classes('katex').length,tokens.length,route);
  formulas+=tokens.length;
  assert.equal(classes('figure').length,(prose.match(/!\[/g)||[]).length,route);
  images+=classes('figure').length;
  for(const [,key] of prose.matchAll(/<a name="([\w-]+)">/g)) {
    assert(ids.includes(key),route+'#'+key);
  }
  assert(index.some(r=>r.url===route),route+' 缺少索引');
  if(p.n) {
    assert(ids.includes('figure'));
    assert(tags('img').some(el=>attr(el,'src')?.endsWith('/guide-'+p.n+'.svg')));
    const pager=classes('pager')[0];
    const pair=tree(pager).filter(t=>t.tagName==='a').map(a=>attr(a,'href'));
    const n=Number(p.n);
    assert.deepEqual(pair,[base+(n>1?'lesson/'+pad(n-1)+'/':'start/'),base+(n<27?'lesson/'+pad(n+1)+'/':'labs/08/#exam')]);
    assert(index.some(r=>r.url==='practice/#q'+p.n));
  }
}
for(const {lab,count} of parts) {
  for(let j=1;j<=count;j++) assert(index.some(r=>r.url===lab.route+'#lab'+pad(j)),lab.route+' 搜索缺少实验 '+j);
}
for (const item of index) refs.push(['',base+item.url]);
for (const [,file] of read('assets/katex.css').matchAll(/url\(([^)]+)\)/g)) refs.push(['',base+'assets/'+file]);
for (const [route,ref] of refs) {
  const url=new URL(ref,'https://bryce-come.github.io'+base+route);
  if(url.origin===cloudOrigin&&['/','/signout-with-chatgpt'].includes(url.pathname)) continue;
  if(url.host==='colab.research.google.com'){
    assert(ref.startsWith('https://colab.research.google.com/github/Bryce-come/AI-Learning/blob/main/website/colab/'),ref);
    continue;
  }
  if(url.host==='github.com') {
    assert(url.href.startsWith('https://github.com/Bryce-come/AI-Learning'),ref);
    continue;
  }
  assert(url.hostname==='bryce-come.github.io' && url.pathname.startsWith(base),route+' → '+ref);
  const file=decodeURIComponent(url.pathname.slice(base.length));
  assert(fs.statSync(path.join(dir,file)+(file.endsWith('/')||file===''?'index.html':'')).isFile(),route+' → '+ref);
  if(url.hash) assert(anchors.get(file)?.has(decodeURIComponent(url.hash.slice(1))),route+' → '+ref);
}
console.log(`校验通过　${docs.size} 份文档，${jobs.length} 个运行页，${programs} 段代码，${formulas} 处公式，${images} 处图示，${index.length} 条索引，${refs.length} 个引用（含重复导航）`);
