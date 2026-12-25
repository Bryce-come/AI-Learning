import fs from 'node:fs';
import path from 'node:path';
import { icons } from 'lucide';
import MarkdownIt from 'markdown-it';
import katex from 'katex';
import hljs from 'highlight.js';
import { parseFragment } from 'parse5';

export const base = '/AI-Learning/';
export const github = 'https://github.com/Bryce-come/AI-Learning';
export const site = 'https://bryce-come.github.io' + base;
export const pad = n => String(n).padStart(2, '0');
export const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
export function icon(name, size = 20) {
  const body = icons[name].map(([tag, attrs]) => `<${tag} ${Object.entries(attrs).map(([k,v])=>`${k}="${v}"`).join(' ')}/>`).join('');
  return `<svg class="ico" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
}

export const pages = new Map();
export const parts = [];
export const lessons = [];
export const search = [];
export const files = new Set();
function page(file, route, kind, extra={}) {
  const text = fs.readFileSync('../'+file,'utf8').replace(/^\uFEFF/,'').replaceAll('\r','');
  const title = text.split('\n')[0].replace(/^# /,'').replace(/^\d+　/,'');
  const p = {file,route,kind,title,text,...extra};
  pages.set(file,p);
  return p;
}

page('README.md','resources/','课程资料');
page('START.md','start/','零基础导读');
page('STUDY.md','path/','学习路线');
page('PRACTICE.md','practice/','章节自测');
page('REVIEW.md','review/','复核记录');
for (let i=1;i<=8;i++) {
  const folder = 'part-'+pad(i);
  const lab = page(folder+'/README.md',`labs/${pad(i)}/`,'实验手册',{part:i});
  const data = page(folder+'/data/README.md',`data/${pad(i)}/`,'配套数据',{part:i});
  const [label,title] = lab.title.split('　');
  const count = (lab.text.match(/<a name="lab\d+">/g)||[]).length;
  const chapters = fs.readdirSync('../'+folder+'/lessons').filter(s=>/^\d\d\.md$/.test(s)).sort().map(name=>{
    const n=name.slice(0,2);
    return page(folder+'/lessons/'+name,'lesson/'+n+'/','讲义',{part:i,n});
  });
  parts.push({i,label,title,folder,chapters,count,lab,data});
  lessons.push(...chapters);
}

function resolve(p, href) {
  if (href.startsWith('#') || href.startsWith('https://')) return href;
  const [rel,hash] = href.split('#');
  const target = path.posix.normalize(path.posix.join(path.posix.dirname(p.file),decodeURIComponent(rel)));
  if (target.startsWith('../') || !fs.statSync('../'+target).isFile()) throw Error(p.file+' → '+href);
  if (target==='README.md' && !hash) return base;
  const doc = pages.get(target);
  if (!doc) files.add(target);
  return base+(doc ? doc.route : 'files/'+target)+(hash?'#'+hash:'');
}

// Parse math before Markdown can interpret underscores, punctuation or backslashes.
// Code spans, fenced programs and the course's named anchors keep their own syntax.
const md = new MarkdownIt({html:true,linkify:false,typographer:false});
md.inline.ruler.before('escape','formula',(state,silent)=>{
  if (state.src[state.pos]!=='$') return false;
  const end=state.src.indexOf('$',state.pos+1);
  if (end<0 || end===state.pos+1) return false;
  if (!silent) state.push('formula','math',0).content=state.src.slice(state.pos+1,end);
  state.pos=end+1;
  return true;
});
md.block.ruler.before('fence','equation',(state,start,end,silent)=>{
  const line=i=>state.src.slice(state.bMarks[i],state.eMarks[i]).trim();
  if (line(start)!=='$$') return false;
  if (silent) return true;
  let stop=start+1;
  while(stop<end && line(stop)!=='$$') stop++;
  if(stop===end) throw Error('未闭合公式 '+start);
  const token=state.push('equation','math',0);
  token.block=true;
  token.content=state.getLines(start+1,stop,0,false);
  state.line=stop+1;
  return true;
},{alt:['paragraph']});
const math=(tex,displayMode)=>katex.renderToString(tex,{displayMode,throwOnError:true,strict:'ignore',trust:false});
md.renderer.rules.formula=(tokens,i)=>math(tokens[i].content,false);
md.renderer.rules.equation=(tokens,i)=>`<div class="equation" tabindex="0">${math(tokens[i].content,true)}</div>\n`;
md.renderer.rules.fence=(tokens,i,options,env)=>{
  const {content,info}=tokens[i];
  const lang=info.trim();
  const code=hljs.getLanguage(lang)?hljs.highlight(content,{language:lang}).value:esc(content);
  const j=lang==='python' && env.page.kind==='实验手册' ? (env.program=(env.program??-1)+1) : 0;
  const run=j>0?`<a class="run-link" href="${base}run/${pad(env.page.part)}/${pad(j)}/">${icon('Play',14)}在线运行</a>`:'';
  return `<div class="program"><div class="program-head">${run}${esc(lang||'代码')}<button type="button" data-wrap aria-pressed="false">${icon('WrapText',16)}<span>自动换行</span></button><button type="button" data-copy>${icon('Copy',15)}<span>复制</span></button></div><pre tabindex="0"><code>${code}</code></pre></div>\n`;
};

const tidy = s=>s.replace(/\s+/g,' ').trim();
const attr=(node,key)=>node.attrs?.find(a=>a.name===key)?.value;
const heading = tag=>/^h[2-5]$/.test(tag);
const mathText = node=>node.tagName==='annotation' ? node.childNodes[0]?.value : node.childNodes?.map(mathText).join('')||'';
function plain(node) {
  if (node.nodeName==='#text') return node.value;
  if (attr(node,'class')==='program-head') return '';
  if (attr(node,'class')==='katex') return mathText(node);
  if (node.tagName==='img') return attr(node,'alt') || '';
  const sep=/^(tr|th|td|p|li|summary)$/.test(node.tagName)?' ':'';
  return (node.childNodes||[]).map(plain).join('')+sep;
}

function indexPage(p,body) {
  const outline=[];
  let section='',hash='',paragraphs=[];
  const commit=()=>{
    const text=tidy(paragraphs.join(' '));
    if(text || section) search.push({url:p.route+hash,kind:p.kind,title:(p.n?`第 ${p.n} 章　`:'')+p.title,section,text});
    paragraphs=[];
  };
  let anchor='';
  for (const el of parseFragment(body).childNodes.filter(el=>el.tagName)) {
    if(attr(el,'class')==='anchor') {
      commit();
      hash='#'+attr(el,'id');
      anchor=hash;
      section='';
      continue;
    }
    const t=tidy(plain(el));
    if (heading(el.tagName)) {
      if(!anchor) commit();
      const id=attr(el,'id');
      hash=anchor || '#'+id;
      section=t;
      if (el.tagName==='h2' || (!p.n && el.tagName==='h3')) {
        outline.push({id,label:t,sub:el.tagName==='h3'});
      }
    } else {
      if (anchor && /^#lab\d/.test(anchor)) section=t.split('。')[0].slice(0,58);
      paragraphs.push(t);
    }
    anchor='';
  }
  commit();
  return outline;
}

function imageSize(filename) {
  const data=fs.readFileSync('../'+filename);
  if(filename.endsWith('.png')) return [data.readUInt32BE(16),data.readUInt32BE(20)];
  const [,width,height] = data.toString().match(/viewBox="0 0 (\d+) (\d+)"/);
  return [width,height];
}

md.renderer.rules.image=(tokens,i,opts,env,self)=>{
  const t=tokens[i],src=resolve(env.page,t.attrGet('src'));
  const [width,height]=imageSize(src.slice((base+'files/').length));
  const alt=self.renderInlineAsText(t.children,opts,env);
  return `<button class="figure" type="button" aria-label="放大图解　${esc(alt)}"><img width="${width}" height="${height}" loading="lazy" decoding="async" src="${esc(src)}" alt="${esc(alt)}"><span>${icon('ZoomIn',17)}</span></button>`;
};
md.renderer.rules.link_open=(tokens,i,opts,env,self)=>{
  const t=tokens[i],href=resolve(env.page,t.attrGet('href'));
  t.attrSet('href',href);
  if(href.startsWith(base+'files/')) t.attrSet('download','');
  return self.renderToken(tokens,i,opts);
};
md.renderer.rules.heading_open=(tokens,i,opts,env,self)=>{
  tokens[i].attrSet('id','s-'+(++env.count));
  return self.renderToken(tokens,i,opts);
};
md.renderer.rules.table_open=()=>'<div class="scroll-table" tabindex="0"><table>\n';
md.renderer.rules.table_close=()=>'</table></div>\n';

export function render(p) {
  let source=p.text.slice(p.text.indexOf('\n')).trim();
  if(p.n) {
    // Replace the repository's previous/next line with the site's reading controls.
    source=source.split('\n').slice(1).join('\n').split('\n---\n').at(0);
  }
  source=source.replace(/^<a name="([\w-]+)"><\/a>$/gm,'<div class="anchor" id="$1"></div>\n')
    .replace(/^<details>$/gm,'<details class="answer">');
  const body=md.render(source,{page:p,count:0});
  return {body,outline:indexPage(p,body)};
}
