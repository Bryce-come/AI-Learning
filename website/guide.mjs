import fs from 'node:fs';
import assert from 'node:assert/strict';
import hljs from 'highlight.js';
import {parts,pad,esc,icon} from './course.mjs';
import {jobs} from './labs.mjs';

// A guide is bound to one lab, one actual statement and one original notebook cell.
export const guides=new Map();
for(const {i,count,folder} of parts){
  const rows=JSON.parse(fs.readFileSync('guides/'+pad(i)+'.json','utf8'));
  const book=JSON.parse(fs.readFileSync('../'+folder+'/exercises.ipynb','utf8'));
  const cells=book.cells.filter(c=>c.cell_type==='code').map(c=>c.source.join('').trimEnd());
  assert.equal(rows.length,count,folder);
  for(const [index,g] of rows.entries()){
    const id=pad(i)+'/'+pad(index+1);
    const job=jobs.find(j=>j.id===id);
    assert.equal(g.id,id);
    const original=cells[index+1];
    const fields=['goal','focus','task','explain','expect','question','hint'];
    if(job.note) fields.push('compare','observation');
    else assert.equal(job.code,original,id+' 原始代码变更需注明差异');
    for(const key of fields) assert(g[key]?.trim() && g[key]===g[key].trim(),id+' '+key);
    assert.equal(!!g.compare,!!job.note,id);
    assert(g.question.endsWith('？'),id);
    const lines=job.code.split('\n');
    const matches=lines.filter(s=>s.includes(g.focus));
    assert.equal(matches.length,1,id+' 定位须唯一 '+g.focus);
    guides.set(id,{...g,line:lines.indexOf(matches[0])+1,statement:matches[0].trim(),original,prelude:cells[0]});
  }
}
assert.equal(guides.size,132);
assert.equal([...guides.values()].filter(g=>g.compare).length,46);
for(const key of ['goal','task','explain','expect','question','hint']){
  assert.equal(new Set([...guides.values()].map(g=>g[key])).size,guides.size,'重复内容 '+key);
}

const snippet=code=>`<pre tabindex="0"><code>${hljs.highlight(code,{language:'python'}).value}</code></pre>`;
export function guide(job,colab){
  const g=guides.get(job.id);
  const jump=`<button type="button" class="show-line" disabled>${icon('ScanLine',15)}<span>定位第 ${g.line} 行</span></button>`;
  const panels=[
    ['steps','操作步骤',`<ol>
      <li>点击「运行代码」，等数据加载完毕。记下初始输出，点结果栏的「核对」查看预期。</li>
      <li>${jump} 读这一行的「代码讲解」。${esc(g.task)}</li>
      <li>回到「思考题」，先写下自己的判断，再展开提示。</li>
    </ol>`],
    ['walk','代码讲解',`<div class="walk-line">${jump}<code>${esc(g.statement)}</code></div><p>${esc(g.explain)}</p>`],
    ['expect','预期结果',`<p>${esc(g.expect)}</p><small>按初始代码核对。修改过代码时，先备份需要保留的内容，再点「重置」重跑。</small>`],
    ['think','思考题',`<p>${esc(g.question)}</p><details class="hint"><summary>查看提示</summary><p>${esc(g.hint)}</p></details>`]
  ];
  if(g.compare) panels.push(['compare','原版对照',`<p>${esc(g.compare)}</p>
    <div class="observed"><h3>两版实跑记录</h3><p>${esc(g.observation)}</p></div>
    <details class="source-cell"><summary>查看原版实验代码</summary>${snippet(g.original)}</details>
    <details class="source-cell"><summary>查看原版公共准备</summary>${snippet(g.prelude)}</details>
    <a target="_blank" rel="noopener noreferrer" href="${colab}">在 Colab 打开原版 ${icon('ExternalLink',14)}</a><small>需登录 Google，先运行公共准备。</small>`]);
  return `<section class="lab-guide" aria-label="实验学习指南" data-focus="${esc(g.focus)}">
    <div class="aim"><h2>${icon('Target',18)}实验目的</h2><p>${esc(g.goal)}</p></div>
    <div class="guide-switch" role="tablist" aria-label="实验学习内容">
    ${panels.map(([id,label],i)=>`<button type="button" id="tab-${id}" role="tab" aria-controls="panel-${id}" aria-selected="${i===0}" tabindex="${i?-1:0}">${label}</button>`).join('')}
    </div>
    ${panels.map(([id,,content],i)=>`<div id="panel-${id}" class="guide-panel" role="tabpanel" aria-labelledby="tab-${id}" tabindex="0"${i?' hidden':''}>${content}</div>`).join('')}
    <div id="line-notice" role="status"></div>
  </section>`;
}
