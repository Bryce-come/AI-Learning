import fs from 'node:fs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {base,parts,pad,esc,icon} from './course.mjs';
import {guides} from './guide-data.mjs';

export const questions=new Map();
for(const part of parts){
  const key=pad(part.i);
  const rows=JSON.parse(fs.readFileSync('questions/'+key+'.json','utf8'));
  assert.equal(rows.length,part.count,key);
  // Use the handbook anchors, so the chapter tree has a single source of truth.
  let chapter;
  for(const [,type,num] of part.lab.text.matchAll(/<a name="(ch|lab)(\d\d)"/g)){
    if(type==='ch'){
      chapter=part.chapters.find(c=>c.n===num);
      continue;
    }
    const id=key+'/'+num;
    const row=rows[+num-1];
    const {question}=guides.get(id);
    assert(chapter && row.id===id && !questions.has(id),id);
    const {options,answer,topic,explanation}=row;
    assert.equal(options.length,3,id);
    assert.equal(new Set(options).size,3,id);
    assert(Number.isInteger(answer) && answer>=0 && answer<options.length,id);
    for(const s of [...options,topic,explanation]) assert(s.trim() && s===s.trim(),id);
    assert(explanation.length>=30 && explanation!==guides.get(id).hint,id);
    // Retain visits and runs, but retire a grade if the prompt or key changes.
    const rev=createHash('sha256').update(JSON.stringify([question,options,answer])).digest('hex').slice(0,12);
    questions.set(id,{...row,question,chapter,part:key,rev});
  }
}
assert.equal(questions.size,132);
for(const field of ['question','topic','explanation']) assert.equal(new Set([...questions.values()].map(q=>q[field])).size,132,field);
export const syllabus=[...questions.values()].map(q=>q.id+'@'+q.rev).join(' ');

export function quiz(g){
  const q=questions.get(g.id);
  return `<form id="quiz" autocomplete="off" data-key="${q.answer}" data-members="${members(q.chapter).join(' ')}" novalidate>
    <div class="quiz-bar"><span>${icon('CircleDot',14)}单选题</span>${esc(q.topic)}<small id="quiz-count"></small></div>
    <fieldset><legend>${esc(q.question)}</legend>
      <div id="choices">${q.options.map((o,i)=>`<label class="choice"><input type="radio" name="choice" required value="${i}"><b>${'ABC'[i]}</b><span>${esc(o)}</span><em></em></label>`).join('')}</div>
    </fieldset>
    <div class="quiz-actions"><button class="primary" id="grade" type="submit" disabled>提交答案</button>
      <button class="secondary" id="retry" type="button" hidden>${icon('RotateCcw',15)}再答一次</button>
      <details class="hint"><summary>查看提示</summary><p>${esc(g.hint)}</p></details>
    </div>
    <div class="verdict" hidden>${icon('CircleCheck',20)}${icon('CircleAlert',20)}<div id="judgement" tabindex="-1" role="status" aria-live="polite"></div></div>
    <div id="feedback" hidden><h3>答案解析</h3><p>${esc(q.explanation)}</p>
      <div class="quiz-links"><a href="${base+q.chapter.route}">${icon('BookOpen',15)}回看第 ${q.chapter.n} 章</a>
        <button type="button" id="read-code">${icon('CodeXml',16)}对照代码</button>
        <a id="follow" href="${base}progress/">学习进度</a></div>
    </div>
    <div class="quiz-links quiz-end"><a href="${base}progress/" data-total>学习进度</a>
      <a href="${base}progress/#mistakes" data-wrong>错题本</a><span>记录仅保存在当前浏览器</span></div>
  </form>`;
}

const all=[...questions.values()];
// Keep each shortcut usable without JavaScript. A saved grade can refine its target.
const members=c=>all.filter(q=>q.chapter===c).map(q=>q.id);
export function chapterPractice(c){
  const group=members(c);
  return `<a class="chapter-practice" data-group="${group.join(' ')}" data-lesson-name="${esc(c.title)}"
    href="${base}run/${group[0]}/?practice=chapter#quiz" aria-label="${esc(c.title)}，${group.length} 道练习">
    ${icon('PencilLine',15)}<span>${group.length} 道练习</span></a>`;
}

function atlas(){
  return `<div class="atlas" role="group" aria-label="按篇查看答题分布，选择篇目可筛选下方清单">
    <div class="atlas-key"><strong>答题分布</strong><span>每格一题，点篇名筛选</span>
      <span class="atlas-pass">已通过</span><span class="atlas-wrong">待复习</span><span class="atlas-new">未作答</span></div>
    <div class="atlas-groups">${parts.map(p=>`<button type="button" data-volume="${pad(p.i)}" aria-pressed="false" title="${esc(p.title)}">
      <span>${p.label}<small>0/${p.count}</small></span>
      <span class="cells" aria-hidden="true">${all.filter(q=>q.part===pad(p.i)).map(q=>`<i data-cell="${q.id}"></i>`).join('')}</span>
    </button>`).join('')}</div>
  </div>`;
}

function row(q){
  return `<div class="topic-row" data-item="${q.id}">
    <div class="topic-info"><small>实验 ${q.id.slice(-2)} <span data-run></span></small>
      <a href="${base}run/${q.id}/#quiz" class="topic-name">${esc(q.topic)}</a>
      <p>${esc(q.question)}</p></div>
    <div class="topic-state"><strong>未作答</strong><small></small></div>
    <a class="topic-action" href="${base}run/${q.id}/#quiz">去作答</a>
  </div>`;
}
export function dashboard(){
  const filters=[['all','全部'],['mistakes','待复习'],['fixed','已订正'],['new','未作答'],['pass','已通过']];
  return `<main class="wrap progress-page" id="main">
    <div class="progress-heading"><h1>学习进度</h1><a id="recent-lesson" hidden href="${base}"></a><a href="${base}labs/">${icon('FlaskConical',17)}实验目录</a></div>
    <section class="progress-overview" aria-label="实验学习概况">
      <div class="progress-stats">
        <div class="progress-score"><span><b id="passed">0</b> / ${all.length} 题已通过</span><strong id="percentage">0%</strong></div>
        <div class="progress-track" aria-hidden="true"><span id="track-ok"></span><span id="track-review"></span></div>
        <div class="progress-counts">
          <span>看过实验 <b id="visited">0</b></span><span>运行成功 <b id="executed">0</b></span><span>已作答 <b id="answered">0</b></span>
          <a href="#mistakes">${icon("Bookmark",16)}<span data-wrong>错题本</span></a>
        </div>
      </div>
      <div class="resume">
        <small id="resume-label">从第一题开始</small>
        <h2 id="resume-title">${esc(all[0].topic)}</h2>
        <div><a class="primary" id="resume" href="${base}run/01/01/">开始学习</a>
          <a id="next" href="${base}run/01/01/#quiz">继续答题</a></div>
      </div>
      ${atlas()}
    </section>
    <p class="local-note">${icon('Monitor',15)}<span>访客记录仅保存在本机。登录云端版后可跨设备学习。通过数按每题最近一次作答计算，包含已订正的题目。清除站点数据会删除本机记录。</span><button id="local-account" type="button">登录与备份</button></p>
    <div id="storage-status" role="status"></div>
    <section aria-label="按知识点复习" class="topic-book" id="mistakes">
      <div class="topic-head"><h2 id="book-heading">知识点清单</h2>
        <select id="volume-filter" aria-label="筛选课程篇目"><option value="">全部 8 篇</option>
          ${parts.map(p=>`<option value="${pad(p.i)}">${p.label}　${esc(p.title)}</option>`).join('')}
        </select>
      </div>
      <div class="book-switch" role="group" aria-label="筛选答题状态">${filters.map(([id,name])=>`<button type="button" id="filter-${id}" data-filter="${id}" aria-pressed="${id==='all'}">${name} <span></span></button>`).join('')}</div>
      <div class="study-tools">
        <span id="filter-summary" role="status"></span>
        <button id="expand" type="button">全部展开</button>
        <a class="primary" href="${base}progress/" id="start-review" hidden>开始复习</a>
      </div>
      <p id="no-matches" hidden></p>
      ${parts.map(p=>`<section class="study-part" data-unit="${pad(p.i)}">
        <h3>${p.label}　${esc(p.title)}<span></span></h3>
        ${p.chapters.map(c=>`<details class="study-chapter" data-chapter="${c.n}">
          <summary><span class="chapter-no">${c.n}</span><span>${esc(c.title)}</span><small></small>${icon('ChevronDown',16)}</summary>
          <div class="chapter-body"><a class="back-lesson" href="${base+c.route}">${icon('BookOpen',15)}回看第 ${c.n} 章讲义</a>
            ${all.filter(q=>q.chapter===c).map(row).join('')}
          </div></details>`).join('')}
      </section>`).join('')}
    </section>
    <noscript>请启用 JavaScript 以保存答题记录并查看进度。</noscript>
  </main>`;
}
