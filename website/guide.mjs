import hljs from 'highlight.js';
import {esc,icon} from './course.mjs';
import {guides} from './guide-data.mjs';
import {quiz} from './questions.mjs';

export {guides};
const snippet=code=>`<pre tabindex="0"><code>${hljs.highlight(code,{language:'python'}).value}</code></pre>`;
export function guide(job,colab){
  const g=guides.get(job.id);
  const jump=`<button type="button" class="show-line" disabled>${icon('ScanLine',15)}<span>定位第 ${g.line} 行</span></button>`;
  const panels=[
    ['steps','操作步骤',`<ol>
      <li>点击「运行代码」，等数据加载完毕。记下初始输出，点结果栏的「核对」查看预期。</li>
      <li>${jump} 读这一行的「代码讲解」。${esc(g.task)}</li>
      <li>回到「思考题」，选出一个答案并提交，对照解析检查自己的推理。</li>
    </ol>`],
    ['walk','代码讲解',`<div class="walk-line">${jump}<code>${esc(g.statement)}</code></div><p>${esc(g.explain)}</p>`],
    ['expect','预期结果',`<p>${esc(g.expect)}</p><small>按初始代码核对。修改过代码时，先备份需要保留的内容，再点「重置」重跑。</small>`],
    ['think','思考题',quiz(g)]
  ];
  if(g.compare) panels.push(['compare','原版对照',`<p>${esc(g.compare)}</p>
    <div class="observed"><h3>两版实跑记录</h3><p>${esc(g.observation)}</p></div>
    <details class="source-cell"><summary>查看原版实验代码</summary>${snippet(g.original)}</details>
    <details class="source-cell"><summary>查看原版公共准备</summary>${snippet(g.prelude)}</details>
    <a target="_blank" rel="noopener noreferrer" href="${colab}">在 Colab 打开原版 ${icon('ExternalLink',14)}</a><small>需登录 Google，先运行公共准备。</small>`]);
  const symbols={steps:'ListOrdered',walk:'CodeXml',expect:'SquareCheckBig',think:'Lightbulb',compare:'GitCompareArrows'};
  return `<section class="lab-guide" aria-label="实验学习指南" data-focus="${esc(g.focus)}">
    <div class="aim"><h2>${icon('Target',18)}实验目的</h2><p>${esc(g.goal)}</p></div>
    <div class="guide-switch" role="tablist" aria-label="实验学习内容">
    ${panels.map(([id,label],i)=>`<button type="button" id="tab-${id}" role="tab" aria-controls="panel-${id}" aria-selected="${i===0}" tabindex="${i?-1:0}">${icon(symbols[id],16)}${label}</button>`).join('')}
    </div>
    ${panels.map(([id,,content],i)=>`<div id="panel-${id}" class="guide-panel" role="tabpanel" aria-labelledby="tab-${id}" tabindex="0"${i?' hidden':''}>${content}</div>`).join('')}
    <div id="line-notice" role="status"></div>
  </section>`;
}
