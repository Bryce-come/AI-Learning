import {guide} from './guide.mjs';
import {base,esc,icon,parts,pad} from './course.mjs';
import {jobs} from './labs.mjs';

export function playground(job,index,version){
  const {id,title,label,folder,data,models,note}=job;
  const [part,num]=id.split('/');
  const unit=parts[+part-1];
  const colab='https://colab.research.google.com/github/Bryce-come/AI-Learning/blob/main/website/colab/'+folder+'.ipynb#scrollTo=lab'+num;
  const step=(n,caption,arrow)=>jobs[n]?`<a href="${base}run/${jobs[n].id}/" title="${esc(jobs[n].title)}">${icon(arrow,16)}${caption}</a>`:'';
  const files=[...data.map(n=>['files/'+folder+'/data/',n]),...models.map(n=>['assets/models/',n])];
  return `<main id="main" class="playground" data-job="${id}">
    <div class="lab-crumb"><a href="${base}labs/#part${part}">实验目录</a>${icon('ChevronRight',14)}<a href="${base+unit.lab.route}#labs">${label}　${esc(unit.title)}</a><a href="${base}progress/" data-total>学习进度</a></div>
    <div class="lab-heading"><h1><small>实验 ${num}</small>${esc(title)}</h1>
      <a href="${base+unit.lab.route}#lab${num}">${icon('BookOpenText',17)}题目与讲解</a></div>
    ${note?`<p class="port"><b>浏览器版</b>${esc(note)}</p>`:''}
    <div id="storage-status" role="status"></div>
    ${guide(job,colab)}
    <section class="workspace" aria-label="在线 Python 实验">
      <div class="bench">
        <div class="bench-head"><b>${icon('CodeXml',18)}Python</b>
          <button id="reset" title="恢复本题初始代码">${icon('RotateCcw',15)}重置</button>
          <button id="run" class="primary" title="Ctrl / ⌘ + Enter" disabled>${icon('Play',16)}运行代码</button>
          <button id="stop" class="primary" hidden>${icon('Square',14)}停止运行</button></div>
        <div id="editor"><pre>${esc(job.code)}</pre></div>
        <div class="bench-foot"><span id="saved">正在准备编辑器</span><span>Ctrl / ⌘ + Enter 运行</span></div>
      </div>
      <div class="bench lab-output">
        <div class="bench-head"><b>${icon('Terminal',18)}运行结果</b><button id="match-guide" type="button" title="回到预期结果">核对</button>
          <span id="status" role="status">待运行</span><button id="clear" title="清空结果" aria-label="清空结果" disabled>${icon('Trash2',16)}</button></div>
        <div id="output" tabindex="0" aria-label="运行结果"><div class="empty">${icon('SquareTerminal',34)}<strong>修改代码，看看结果会怎样变化</strong><p>点击「运行代码」自动载入本篇数据。<br>首次运行需下载 Python 和依赖包，可能需要几十秒。</p></div></div>
        <div class="bench-foot"><span>${icon('Monitor',14)}本地浏览器执行</span><span id="elapsed"></span></div>
      </div>
    </section>
    <div class="lab-bottom">
      <div><details><summary>${icon('Database',16)}配套数据与公共代码${icon('ChevronDown',15)}</summary>
        <div class="resources"><p>每次运行，系统先载入下列文件并执行公共代码。试试在编辑器中加入 <code>print(list(DATA.iterdir()))</code>。</p>
        <div class="file-links">${files.map(([p,n])=>`<a href="${base+p+n}" download>${icon('Download',14)}${n}</a>`).join('')}
        <a href="${base+unit.data.route}">数据说明 ↗</a></div>
        <pre tabindex="0">${esc(job.setup)}</pre></div></details>
      <details><summary>${icon('BookOpen',16)}原版 Notebook 与运行说明${icon('ChevronDown',15)}</summary>
        <div class="resources"><p>站内使用 WebAssembly，支持本题预置依赖。单次运行限时 3 分钟。修改会保存在当前浏览器，重置可恢复原题。请勿输入密钥或运行来源不明的代码。</p>
        <p>完整实验可在 Google Colab 打开，运行需要登录 Google。先运行第一格公共准备，再运行本篇第 ${num} 题。Colab 会在云端处理你提交的代码和数据。</p>
        <div class="file-links"><a target="_blank" rel="noopener noreferrer" href="${colab}">在 Colab 打开原版 ${icon('ExternalLink',14)}</a>
        <a href="${base}files/${folder}/exercises.ipynb" download>下载 Notebook</a><a href="${base}resources/#run">本地安装说明</a></div></div></details></div>
      <nav aria-label="切换实验">${step(index-1,'上一题','ChevronLeft')}${step(index+1,'下一题','ChevronRight')}</nav>
    </div>
    <noscript>请启用 JavaScript，以便在浏览器中运行实验。</noscript>
    <script type="module" src="${base}assets/editor.js?v=${version}"></script>
  </main>`;
}
