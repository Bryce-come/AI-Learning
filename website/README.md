# 在线学习网站

[打开课程](https://bryce-come.github.io/AI-Learning/) · [回到仓库](../README.md)

网站从仓库根目录的 5 份课程文档、8 份分篇正文、8 份数据说明和 27 份讲义生成。章节、图解、实验、答案和下载入口都沿用仓库里的内容。每章都有独立网址，例如[第 08 章](https://bryce-come.github.io/AI-Learning/lesson/08/)。在 GitHub 修改课程时保留原来的文件名与命名锚点，就能继续使用已有分享链接。

## 在本地预览

在本目录使用 Node.js 24。安装需要联网，启动后浏览和搜索不调用外部服务。先生成页面，再启动本地服务器。

```bash
npm ci --ignore-scripts
npm run build
npm test
npm run preview
```

访问 `http://127.0.0.1:4173/AI-Learning/`。修改 Markdown 后重新运行 `npm run build`。网站使用项目路径 `/AI-Learning/`，直接双击 HTML 文件会导致资源路径不正确。

## 两轮网站检查

1. `npm test` 从构建后的 HTML 提取公式原文、代码块和图片，逐页与 Markdown 对照。检查章节顺序、上一章与下一章、132 个实验的搜索入口、链接、锚点、字体与数据文件。
2. 首次运行 `npx playwright install --only-shell chromium`，然后运行 `npm run test:browser`。它会启动临时服务器，模拟手机触控与桌面键盘操作，覆盖目录、搜索、答案、公式、图片、换行、复制、续读与下载。依次按 320、390、1024、1440 像素检查各页布局。Linux 若缺少系统依赖，可在安装浏览器时加 `--with-deps`。

[发布流程](../.github/workflows/pages.yml)在推送到 `main` 或手动触发时执行两轮检查。全部通过后才发布 `dist/AI-Learning/`，构建产物无需提交。可设置环境变量 `SITE_URL=https://bryce-come.github.io/AI-Learning/` 并执行 `npm run test:browser`，复查线上交互和代表页面。课程里的 Python 实验仍按[课程复核说明](../REVIEW.md)单独运行。

## 实现与数据

- `course.mjs` 负责 Markdown 路由、KaTeX 预渲染、代码高亮和全文索引。`build.mjs` 生成 HTML，`art.mjs` 绘制封面和篇章图标。
- `app.js` 在浏览器内搜索。首次打开搜索时才下载 `search.json`。搜索词不会提交给搜索服务。最近打开的章号与明暗主题只保存在当前浏览器，清除站点数据会同时清除记录。
- 公式字体、图解、Notebook 和配套数据随站点发布。打开网站即可阅读，运行 Python 仍需下载数据并使用对应实验环境。
