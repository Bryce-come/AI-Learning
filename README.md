# AI 学习笔记

从机器学习基础到大模型应用，跟着例题推公式、写代码、查错误。

**[阅读第一篇 · 机器学习基础与数据工程](part-01/README.md)**　|　[16 个实验](part-01/exercises.ipynb)　|　[数据说明](part-01/data/README.md)　|　[打包下载](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)

## 第一篇　从一张表到可信的模型

把所有样本都判成负类，为什么还有 94% 的准确率？给模型换个计量单位，为什么 45 朵花里有 12 朵会改判？从这两个问题出发，可以直接跳到对应实验，也可以按章阅读。

| 章节 | 关键问题 | 案例与实验 |
| --- | --- | --- |
| [01　Python、NumPy、Pandas 与可视化](part-01/README.md#ch01) | 一行代表谁，缺失和异常如何影响分母 | 01–05　成绩录入、数组广播、分组统计、员工表清洗、图表 |
| [02　回归、分类与聚类](part-01/README.md#ch02) | 模型在优化什么，哪些结果会随单位改变 | 06–10　最小二乘、房价诊断、近邻投票、鸢尾花、商场分群 |
| [03　特征工程、集成学习与评估](part-01/README.md#ch03) | 训练有没有提前看到答案，阈值应该定在哪 | 11–16　折内特征选择、过拟合、树模型、告警成本、时间窗口 |

### 按问题查找

- [员工表已经没有空值，为什么还有 4 个 ID 冲突？](part-01/README.md#clean)
- [房价回归标准化前后分数一样，为什么还要调整处理顺序？](part-01/README.md#house)
- [KNN 的票数对了，为什么图上圈出的学生却错了？](part-01/README.md#knn)
- [把花萼长度放大 100 倍，哪些模型改判了？](part-01/README.md#iris)
- [94% 的准确率漏掉了多少正例？](part-01/README.md#threshold)
- [为什么要复核 1,695 条告警，才能找出 89 个正例？](part-01/README.md#projects)
- [光伏预测中的上一行一定是 15 分钟前吗？](part-01/README.md#time)

<a name="run"></a>

## 运行实验

在 GitHub 上可直接阅读正文与实验手册。想运行代码时，先下载并解压整个仓库，或使用 Git 克隆仓库。进入含有 `part-01` 的根目录，使用 Python 3.13 创建虚拟环境。首次安装依赖需要联网。

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r part-01/requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab part-01/exercises.ipynb
```

**macOS / Linux**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r part-01/requirements.txt
.venv/bin/python -m jupyterlab part-01/exercises.ipynb
```

在 Notebook 中先运行“公共准备”，然后可以直接选任一实验，或从头运行全部单元。七份 CSV 和三张图都在仓库中。风控实验只用四个汇总计数。运行时无需额外下载数据、申请 API 密钥或连接外部服务。

如果已经有 Python 环境，也可以直接运行[正文中的代码块](part-01/README.md#setup)。完成后用[六道复盘题和交付检查表](part-01/README.md#review)自测。

## 系列计划

目前已发布第一篇。后续各篇沿用同一章号体系，按主题逐步补充正文和实验。

| 篇章 | 主题 | 章节 |
| --- | --- | --- |
| [第一篇](part-01/README.md) | 机器学习基础与数据工程 | 01–03 |
| 第二篇 | 文本表示与神经网络 | 04–06 |
| 第三篇 | 序列建模、注意力与预训练语言模型 | 07–10 |
| 第四篇 | 大模型训练、参数高效微调与对齐 | 11–13 |
| 第五篇 | 提示工程、检索增强与评测 | 14–16 |
| 第六篇 | 智能体、多模态、对话与推荐 | 17–21 |
| 第七篇 | 模型优化、推理一致性与部署 | 22–24 |
| 第八篇 | 信用卡风控、行情分析与光伏发电预测 | 25–27 |
