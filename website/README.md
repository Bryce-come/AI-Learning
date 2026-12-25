# 在线学习网站

[打开课程](https://bryce-come.github.io/AI-Learning/) · [回到仓库](../README.md)

网站从仓库根目录的 5 份课程文档、8 份分篇正文、8 份数据说明和 27 份讲义生成。章节、图解、实验、答案和下载入口都沿用仓库里的内容。每章都有独立网址，例如[第 08 章](https://bryce-come.github.io/AI-Learning/lesson/08/)。在 GitHub 修改课程时保留原来的文件名与命名锚点，就能继续使用已有分享链接。

## 在本地预览

在本目录使用 Node.js 24 和 Python 3.10 或以上版本。安装需要联网，启动后浏览和搜索不调用外部服务。先生成页面，再启动本地服务器。

```bash
npm ci --ignore-scripts
python prepare.py
node colab.mjs --check
npm run build
npm test
npm run preview
```

访问 `http://127.0.0.1:4173/AI-Learning/`。修改 Markdown 后重新运行 `npm run build`。网站使用项目路径 `/AI-Learning/`，直接双击 HTML 文件会导致资源路径不正确。

## 在线运行

[实验目录](https://bryce-come.github.io/AI-Learning/labs/)按八篇排列。实验手册的 Python 代码旁也有入口。用键盘 Ctrl + Enter 或 ⌘ + Enter 运行，手机点「运行代码」。在[成绩题](https://bryce-come.github.io/AI-Learning/run/01/01/)里把 120 分改成 75 分，重新观察有效人数和及格率。遇到死循环可点「停止运行」，改错后直接重跑。

- 每题一个网址。分享网址只分享题目。修改保存在当前浏览器的本地存储。重置恢复原题，清除站点数据会删除所有草稿。
- 首次运行按题加载 Python、依赖、数据和必要的模型文件，建议使用稳定的网络及较新的浏览器。每次重跑都会新建 Python 全局变量字典并还原课程数据。模块缓存可能保留，彻底重启可刷新页面。单次最长 3 分钟，最多显示 12 张图和 12 万字符的文本。
- 网站通过 Web Worker 在设备上执行代码，不向后台提交代码。浏览器支持随题预置的库，不能直接执行任意系统命令、安装本机扩展或启动对外服务。不要粘贴不可信代码或敏感信息。手机内存不足时，可关闭其他页面后重试。
- 86 道沿用原始实验主体，46 道适配了代码或公共准备。各题显示具体差异。NumPy 和 Autograd 负责部分原用 PyTorch 或 Gensim 的算法。浏览器中的 ONNX 题加载课内导出的模型，在 WebAssembly 上执行推理。服务题采用进程内请求。随机结果、训练轮数、时延和库版本可能与原课不同。
- 「原版 Notebook 与运行说明」提供原始下载及可选 Google Colab 入口。Colab 需要账号与云端运行时，先执行公共准备，再找到对应题号。云端预装包会变化，严格复现仍按各篇锁定的依赖运行。

## 实验学习指南

每题先读实验目的，按步骤运行，再点「核对」对照输出。用「代码讲解」中的定位按钮选中关键表达式，弄清这行对结果的影响。回答思考题后可以展开提示。[第七篇实验 04](https://bryce-come.github.io/AI-Learning/run/07/04/)还提供原版对照，能查看原始实验、公共准备和两版的一次实跑记录。记录中的随机值和时间只作示例。

指南源文件在 [guides](guides/) 目录，每篇一个 JSON 文件。每题按题号关联目标、定位片段、具体操作、原理、预期、思考题及提示。适配题另有实现差异和实跑观察。原版代码直接来自各篇 Notebook。若更换算法或数据，请同步核查讲解、定位片段和 [输出检查项](expected.json)。定位片段在原题中须唯一，浏览器中若已修改该行，会保留草稿并提示无法定位。

## 两轮网站检查

1. `npm test` 从构建后的 HTML 提取公式原文、代码块和图片，逐页与 Markdown 对照。检查章节顺序、上一章与下一章、132 个实验的搜索入口、链接、锚点、字体与数据文件。
2. 首次运行 `npx playwright install --only-shell chromium`，然后运行 `npm run test:browser`。它会启动临时服务器，模拟手机触控与桌面键盘操作，覆盖目录、搜索、答案、公式、图片、换行、复制、续读与下载。依次按 320、390、1024、1440 像素检查各页布局。Linux 若缺少系统依赖，可在安装浏览器时加 `--with-deps`。

[发布流程](../.github/workflows/pages.yml)在推送到 `main` 或手动触发时执行两轮检查。全部通过后才发布 `dist/AI-Learning/`，构建产物无需提交。可设置环境变量 `SITE_URL=https://bryce-come.github.io/AI-Learning/` 并执行 `npm run test:browser`，复查线上交互和代表页面。另有 `npm run test:editor` 检查编辑、保存、停止、报错恢复与手机布局，`npm run test:labs` 按依赖分组在 Chromium 中逐一运行 132 题并检查图表。原版 Python 按[课程复核说明](../REVIEW.md)单独验证。

## 实现与数据

- `course.mjs` 负责 Markdown 路由、KaTeX 预渲染、代码高亮和全文索引。`build.mjs` 生成 HTML，`art.mjs` 绘制封面和篇章图标。
- `app.js` 在浏览器内搜索。首次打开搜索时才下载 `search.json`。搜索词不会提交给搜索服务。最近打开的章号与明暗主题只保存在当前浏览器，清除站点数据会同时清除记录。
- 公式字体、图解、Notebook 和配套数据随站点发布。普通阅读不加载 Python。实验运行时由 `prepare.py` 按哈希校验并收集依赖，随站点托管，安装目录和构建缓存不入库。
- `labs.mjs` 提取八篇 Notebook 及手册题名，`python/` 保存适配代码和公共函数。修改原题、依赖或数据后运行 `node colab.mjs` 同步八份云端笔记本并重新构建。首格按文件校验和检查所下载的配套数据。
- `fixtures/generate.py` 在仓库根目录、装好第七和第八篇原版依赖后执行。它导出同一组卷积权重和推理图，并在风险模型的测试集上比较 LightGBM、原始导出与浏览器用算子图。后者只用于本题的有限数值特征。
- 代码编辑使用 CodeMirror，浏览器 Python 使用 Pyodide，推理使用 ONNX Runtime Web。详见[依赖版本](package-lock.json)。
