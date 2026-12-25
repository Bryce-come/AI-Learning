import {login,cloudOrigin} from './login.mjs';
import {dashboard,syllabus,chapterPractice} from './questions.mjs';
import {jobs} from './labs.mjs';
import {playground} from './playground.mjs';
import {buildSync} from 'esbuild';
import {runtime} from './runtime.mjs';
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {cover,mark,emblem} from './art.mjs';
import {base,github,site,pad,esc,icon,pages,parts,lessons,render,files,search} from './course.mjs';

const out = 'dist'+base;
fs.rmSync(out,{recursive:true,force:true});
function write(name,content) {
  fs.mkdirSync(path.dirname(out+name),{recursive:true});
  fs.writeFileSync(out+name,content);
}
function copy(from,to) {
  fs.mkdirSync(path.dirname(out+to),{recursive:true});
  fs.copyFileSync(from,out+to);
}
const uiVersion = createHash('sha256').update(fs.readFileSync('account.js')).update(fs.readFileSync('sync-store.js')).update(fs.readFileSync('progress-data.js')).update(fs.readFileSync('editor.js')).update(fs.readFileSync('worker.mjs')).update(fs.readFileSync('app.js')).update(fs.readFileSync('style.css')).update(fs.readFileSync('study.js')).digest('hex').slice(0,10);
for(const file of ['style.css','app.js','study.js']) copy(file,'assets/'+file);
write('assets/mark.svg',mark);
write('assets/cover.svg',cover());
for(const dep of ['katex','highlight.js','lucide']) copy('node_modules/'+dep+'/LICENSE','assets/'+dep+'-LICENSE.txt');
const katexCSS=fs.readFileSync('node_modules/katex/dist/katex.min.css','utf8').replace(/,url\(fonts\/[^)]+\.(?:woff|ttf)\) format\("[^"]+"\)/g,'');
write('assets/katex.css',katexCSS);
for(const font of fs.readdirSync('node_modules/katex/dist/fonts').filter(f=>f.endsWith('woff2'))) copy('node_modules/katex/dist/fonts/'+font,'assets/fonts/'+font);

const nav = [['','课程目录'],['path/','学习路线'],['labs/','实验手册'],['practice/','章节自测'],['progress/','学习进度']];
const labCount = parts.reduce((n,p)=>n+p.count,0);
const downloads=github+'/archive/refs/heads/main.zip';
const link=(url,label,cls='')=>`<a href="${base+url}" class="${cls}">${label}</a>`;
const button=(data,name,label,cls='')=>`<button type="button" ${data} class="icon-btn ${cls}" title="${label}" aria-label="${label}">${icon(name)}</button>`;
const iconLink=(url,name,text,cls='')=>link(url,icon(name,17)+esc(text),cls);
const active=(route,target)=>route===target || (!target && /^(lesson|start)\//.test(route)) || (target==='labs/' && /^(data|labs|run)\//.test(route));
const navlinks=route=>nav.map(([url,t])=>`<a href="${base+url}"${active(route,url)?' aria-current="page"':''}>${t}</a>`).join('');
const repoIcon=`<svg class="ico" width="21" height="21" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .8a11.5 11.5 0 0 0-3.64 22.4c.58.1.79-.25.79-.56v-2.17c-3.21.7-3.88-1.36-3.88-1.36-.53-1.32-1.28-1.67-1.28-1.67-1.04-.71.08-.7.08-.7 1.16.08 1.77 1.2 1.77 1.2 1.02 1.76 2.69 1.25 3.34.96.1-.75.4-1.25.73-1.54-2.56-.29-5.25-1.28-5.25-5.7 0-1.26.45-2.29 1.19-3.1-.12-.29-.51-1.47.11-3.06 0 0 .97-.31 3.17 1.18a10.9 10.9 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.24 2.77.12 3.06.74.81 1.19 1.84 1.19 3.1 0 4.43-2.7 5.41-5.26 5.7.41.36.78 1.06.78 2.14v3.14c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .8Z"/></svg>`;
const repoButton=`<a href="${github}" aria-label="GitHub 课程仓库" title="GitHub 课程仓库" class="icon-btn repo">${repoIcon}</a>`;
const brand=`<a class="brand" href="${base}">${mark}AI 学习笔记</a>`;
function header(route) {
  return `<header class="header"><div class="bar">
    ${brand}<nav class="tabs" aria-label="网站导航">${navlinks(route)}</nav>
    <div class="tools">
      <button class="find" data-open="site-search" aria-label="全文搜索">${icon('Search',18)}<span>搜索课程内容</span><kbd>/</kbd></button>
      ${button('data-theme','Moon','切换明暗主题','theme')}${repoButton}
      <button type="button" id="account-toggle" aria-label="学员登录与云端同步" title="学员登录与云端同步" aria-haspopup="dialog">${icon('CircleUserRound',20)}<span>登录</span></button>
      ${button('data-open="menu"','Menu','打开导航','menu-button')}
    </div></div><div class="read-progress"></div></header>`;
}

function tree(p) {
  return `<nav aria-label="分章导航" class="tree">
    ${iconLink('start/','BookOpen','零基础导读','tree-start'+(p.route==='start/'?' current':''))}
    ${parts.map(part=>`<details ${p.part===part.i?'open':''}><summary><span>${part.label}</span>${icon('ChevronDown',16)}<strong>${esc(part.title)}</strong></summary>
    ${part.chapters.map(c=>link(c.route,`<b>${c.n}</b>${esc(c.title)}`,c===p?'current':'')).join('')}
    ${iconLink(part.lab.route,'FlaskConical','本篇实验',p===part.lab?'current':'')}
    ${iconLink(part.data.route,'Database','本篇数据',p===part.data?'current':'')}
    </details>`).join('')}</nav>`;
}
function dialogs(p,outline) {
  return `<dialog id="menu" aria-label="网站导航" class="drawer">
      <div class="dialog-title">${brand}${button('data-close','X','关闭导航')}</div>
      <nav class="mobile-links">${navlinks(p.route)}</nav>${tree(p)}
      <a class="github-mobile" href="${github}">${repoIcon}GitHub 仓库</a>
    </dialog>
    <dialog id="sections" aria-label="页内目录" class="drawer">
      <div class="dialog-title">本页目录${button('data-close','X','关闭目录')}</div>${outline}
    </dialog>
    <dialog id="site-search" aria-label="全文搜索">
      <div class="search-box">${icon('Search',22)}<input autocomplete="off" type="search" aria-label="搜索全站内容" placeholder="搜索概念、公式、代码或实验" id="query">
      ${button('data-close','X','关闭搜索')}</div>
      <div class="results"></div><div class="search-status" aria-live="polite"></div>
    </dialog>
    <dialog id="viewer" aria-label="图解大图">
      <div class="dialog-title"><span>图解</span>${button('data-less','ZoomOut','缩小') }${button('data-more','ZoomIn','放大')}${button('data-close','X','关闭大图')}</div>
      <div class="zoom-area"><img alt=""></div>
    </dialog><div id="notice" role="status"></div>`;
}
function frame(p,body,outline='') {
  const study=p.route==='' || !!p.n || p.route.startsWith('run/') || ['labs/','progress/'].includes(p.route);
  const title = p.route ? p.title + ' · AI 学习笔记' : 'AI 学习笔记 · 从零开始学 AI';
  const description = p.n ? p.text.split('\n').filter(s=>s.length>20 && !/^[#>[|]/.test(s))[0].slice(0,120) :
    '从机器学习基础到大模型与真实项目，8 篇课程、27 章讲义、132 个实验。配套数学推导、分章图解、自测与代码。';
  return `<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
  <title>${esc(title)}</title><meta name="description" content="${esc(description)}">
  <meta name="theme-color" content="#087569">
  <link rel="canonical" href="${site+p.route}"><meta property="og:title" content="${esc(title)}"><meta property="og:description" content="${esc(description)}">
  <link rel="icon" href="${base}assets/mark.svg">
  <script>try{document.documentElement.dataset.mode=localStorage.getItem('ai-mode')||'light'}catch{}</script>
  ${p.file?`<link rel="stylesheet" href="${base}assets/katex.css">`:''}
  <link rel="stylesheet" href="${base}assets/style.css?v=${uiVersion}">
  <script defer src="${base}assets/account.js?v=${uiVersion}"></script>
  <script type="module" src="${base}assets/app.js?v=${uiVersion}"></script>
  ${study?`<script type="module" src="${base}assets/study.js?v=${uiVersion}"></script>`:''}
  </head><body data-syllabus="${syllabus}" data-cloud="${cloudOrigin}" data-base="${base}" data-lesson="${p.n||''}">
  <a class="skip" href="#main">跳至正文</a>${header(p.route)}
  ${body}
  ${login()}
  <footer><div class="wrap"><strong>AI 学习笔记</strong>${link('resources/','课程资料')}${link('review/','复核记录')}<a href="${downloads}">${icon('Download',16)} 打包下载</a></div></footer>
  ${dialogs(p,outline)}</body></html>`;
}

// Keep short multi-character terms together in narrow headings.
const heading=title=>esc(title).replace(/可视化|集成学习|评估陷阱|中文预处理|反向传播|多头注意力|编码器|推理方式|实体识别|智能问答|训练语料|指令微调|全量微调|公平比较|知识图谱|图文检索|多模态|故障定位|任务型对话|状态管理|开放域聊天|协同过滤|内容推荐|混合排序|大模型|容器化|风险评分|智能体|数据核验|序列预测|文字解释|光伏发电|时序特征|业务评分/g,term=>`<span class="term">${term}</span>`);
function catalog() {
  return parts.map(({i,label,title,chapters,count,lab,data})=>`<details class="volume tone${i}" open id="part${i}">
    <summary>
      <span class="tile">${emblem(i)}</span>
      <span class="volume-heading"><small><b>${label}</b><span>${chapters.length} 章</span><span>${count} 个实验</span></small><strong>${esc(title)}</strong></span>
      ${icon('ChevronDown',19)}
    </summary>
    <div class="unit-list">${chapters.map(c=>`<div class="unit-pair">${link(c.route,`<span>${c.n}</span><span>${heading(c.title)}</span>`,'unit')}${chapterPractice(c)}</div>`).join('')}</div>
    <div class="unit-extra">${iconLink(lab.route+'#labs','FlaskConical','实验手册')}${iconLink(data.route,'Database','配套数据')}</div>
  </details>`).join('');
}
function home() {
  return `<main id="main" class="wrap home">
    <section class="hero">
      <div><h1>从零开始学 <span>AI</span></h1>
        <p>从机器学习到大模型，结合数学推导、代码与实战项目，<br class="wide">一步步理解 AI 是怎样工作的。</p>
        <div class="stats"><span>${icon('Layers',18)}${parts.length} 篇课程</span><span>${icon('BookOpen',18)}${lessons.length} 章讲义</span><span>${icon('FlaskConical',18)}${labCount} 个实验</span></div>
        <div class="ctas"><a class="primary" data-start href="${base+lessons[0].route}"><span>开始学习</span>${icon('ArrowRight',18)}</a>${iconLink('start/','Compass','零基础导读','secondary')}</div>
      </div><img src="${base}assets/cover.svg" alt="三层相互连接的神经网络节点" width="550" height="320" fetchpriority="high">
    </section>
    <div class="section-heading"><h2>课程目录</h2>
    <a class="home-report" href="${base}progress/">${icon('ChartNoAxesColumn',17)}<span data-total>学习进度</span>${icon('ChevronRight',15)}</a>
    <button type="button" data-toggle>${icon('ChevronsDownUp',17)}<span>全部收起</span></button></div>
    <div class="catalog">${catalog()}</div>
  </main>`;
}
function labs() {
  return `<main id="main" class="wrap lab-index"><h1>实验手册</h1>
    <p>共 ${labCount} 个实验。打开即可运行 Python，配套数据自动加载。按步骤核对输出，在「思考题」提交答案、查看解析，答错的题会自动收进错题本。</p>
    <div class="lab-tools">${iconLink('run/01/01/','Play','运行第一个实验','primary')}<a href="${downloads}" class="secondary">${icon('Download',18)}下载完整课程</a><a class="home-report" href="${base}progress/">${icon('ChartNoAxesColumn',17)}<span data-total>学习进度</span></a><a class="home-report" href="${base}progress/#mistakes">${icon('Bookmark',16)}<span data-wrong>错题本</span></a></div>
    ${parts.map(({i,label,title,lab,data,folder,count})=>`<section id="part${pad(i)}"><div class="lab-row tone${i}">
    <span class="tile">${emblem(i)}</span>
    <div><small>${label}　${count} 个实验</small><h2>${link(lab.route+'#labs',esc(title))}</h2></div>
    <div class="lab-actions">${iconLink(lab.route+'#labs','FlaskConical','查看实验') }${iconLink(data.route,'Database','数据')}<a href="${base}files/${folder}/exercises.ipynb" download>${icon('Download',16)}Notebook</a></div></div>
    <details class="job-list" ${i===1?'open':''}><summary>${icon('Play',15)}在线实验目录 ${icon('ChevronDown',15)}</summary><div>${jobs.filter(j=>j.folder===folder).map(j=>link('run/'+j.id+'/',`<span>${j.id.slice(-2)}</span>${esc(j.title)}<small data-topic-id="${j.id}"></small>${icon('ChevronRight',15)}`)).join('')}</div></details></section>`).join('')}
    </main>`;
}
function reader(p) {
  const {body,outline} = render(p);
  const part = parts[p.part-1], n=Number(p.n);
  const crumb = part ? link('#part'+part.i,part.label)+icon('ChevronRight',14) : '';
  const toc = `<nav class="outline" aria-label="本页目录">${outline.map(({id,label,sub})=>`<a href="#${id}" class="${sub?'sub':''}">${esc(label)}</a>`).join('')}</nav>`;
  const prev = lessons[n-2] || pages.get('START.md');
  const next = lessons[n];
  const selfTest=`practice/#q${p.n}`;
  const action=p.n?`<div class="related">${iconLink(part.lab.route+'#ch'+p.n,'FlaskConical','对应实验') }${iconLink(selfTest,'ListChecks','本章自测') }${iconLink(p.route+'#figure','Images','图解') }${iconLink('path/#run','Terminal','运行说明')}</div>`:'';
  const bottom=p.n?`<div class="after-study">${chapterPractice(p)}${iconLink(selfTest,'ListChecks','做一道章末自测','secondary')}</div>
    <div class="pager"><a href="${base+prev.route}"><small>${icon('ArrowLeft',15)}${n>1?'上一章':'导读'}</small>${esc(prev.title)}</a>
    <a href="${base+(next?.route||part.lab.route+'#exam')}"><small>${next?'下一章':'结课'}${icon('ArrowRight',15)}</small>${esc(next?.title||'结课自测与答辩')}</a></div>`:'';
  const main=`<main class="reader" id="main">
    <aside class="sidebar"><div class="side-label">${icon('LibraryBig',17)}课程目录</div>${tree(p)}</aside>
    <article>
      <div class="crumbs">${link('','首页')}${icon('ChevronRight',14)}${crumb}${p.n?'第 '+p.n+' 章':p.kind}
        <button data-share>${icon('Share2',16)}分享</button></div>
      <h1>${heading(p.title)}</h1>${action}
      <div class="prose">${body}</div>${bottom}
      <a class="source" href="${github}/blob/main/${p.file}">${icon('FileText',16)}查看讲义源文件</a>
    </article>
    <aside class="toc">${outline.length?`<div class="side-label">${icon('List',17)}本页目录</div>${toc}`:''}
      <button data-top>${icon('ArrowUp',16)}回到顶部</button></aside>
    <nav class="mobile-read" aria-label="阅读工具">
      <button data-open="menu">${icon('LibraryBig',18)}课程</button>
      ${outline.length?`<button data-open="sections">${icon('List',18)}本页目录</button>`:''}
      ${p.n?`${iconLink(prev.route,'ChevronLeft',n>1?'上一章':'导读')}${link(next?.route||part.lab.route+'#exam',(next?'下一章':'结课')+icon('ChevronRight',18))}`:`<button data-top>${icon('ArrowUp',18)}顶部</button>`}
    </nav>
    </main>`;
  return frame(p,main,toc);
}

write('index.html',frame({route:''},home()));
write('progress/index.html',frame({route:'progress/',title:'学习进度'},dashboard()));
write('labs/index.html',frame({route:'labs/',title:'实验手册'},labs()));
for(const p of pages.values()) write(p.route+'index.html',reader(p));
for(const file of files) copy('../'+file,'files/'+file);
runtime(out,copy,write);
buildSync({entryPoints:['account.js'],bundle:true,minify:true,format:'iife',outfile:out+'assets/account.js'});
buildSync({entryPoints:['editor.js'],bundle:true,minify:true,format:'esm',outfile:out+'assets/editor.js'});
for(const [index,job] of jobs.entries()){
  const route='run/'+job.id+'/';
  write(route+'index.html',frame({route,title:job.title,part:+job.id.slice(0,2)},playground(job,index,uiVersion)));
}
write('search.json',JSON.stringify(search));
write('404.html',frame({route:'404.html',title:'页面未找到'},`<main id="main" class="wrap lab-index"><h1>没有找到这个页面</h1><p>可以在顶部搜索章节名称，或从课程目录重新进入。</p>${link('','回到课程目录','primary')}</main>`));
write('sitemap.xml',`<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${['','labs/','progress/',...Array.from(pages.values(),p=>p.route)].map(s=>`<url><loc>${site+s}</loc></url>`).join('')}</urlset>`);
write('.nojekyll','');
console.log(`${pages.size} 份课程文档、${files.size} 份资源、${search.length} 条搜索记录`);
