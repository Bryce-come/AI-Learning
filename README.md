# AI 学习笔记

从机器学习基础到大模型应用，跟着例题推公式、写代码、查错误。

**[最新发布 · 第二篇 文本表示与神经网络](part-02/README.md)**　|　[如何运行](#run)　|　[打包下载](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)

| 正文 | 实验手册 | 配套数据 |
| --- | --- | --- |
| [第一篇　机器学习基础与数据工程](part-01/README.md) | [16 个实验](part-01/exercises.ipynb) | [7 份练习表](part-01/data/README.md) |
| [第二篇　文本表示与神经网络](part-02/README.md) | [19 个实验](part-02/exercises.ipynb) | [8 份练习表](part-02/data/README.md) |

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

## 第二篇　从原始文本到向量与梯度

“我喜欢这部电影”和“我不喜欢这部电影”只差一个字。这个字可能在分词、建词表、池化的不同环节失去作用。沿着一条输入查下去，再用手算、数值差分和自动求导核对权重更新。

| 章节 | 关键问题 | 案例与实验 |
| --- | --- | --- |
| [04　中文预处理、词袋与 TF-IDF](part-02/README.md#ch04) | 哪些词被保留下来，哪些内容最终没有进入模型 | 01–05　中文分词、词权重、垃圾邮件、影评分类、手写检索 |
| [05　词向量与句向量](part-02/README.md#ch05) | 两个句子余弦很高，能否直接匹配答案 | 06–12　Word2Vec、GloVe、FastText、问答与文本分析 |
| [06　前向、损失与反向传播](part-02/README.md#ch06) | 如何分清损失变化、正确更新和泛化能力 | 13–19　激活、XOR、卷积池化、手写 RNN 与 PyTorch 核验 |

### 按问题查找

- [为什么两封不同的邮件得到完全相同的分类概率？](part-02/README.md#mail)
- [要找三篇相关文档，为什么只返回两篇？](part-02/README.md#search)
- [如何用 18 个词的内积表复算五个英文句子的相似度？](part-02/README.md#glove)
- [问“猫狗是什么”，为什么得到了水果答案？](part-02/README.md#faq)
- [手写反向传播时，为什么不能再对隐藏状态做一次 Tanh？](part-02/README.md#bptt)
- [训练短评全部答对，拿到新评论时又错在哪？](part-02/README.md#generalize)

<a name="run"></a>

## 运行实验

在 GitHub 上可直接阅读正文与实验手册。想运行代码时，先下载并解压整个仓库，或使用 Git 克隆仓库。进入含有 `part-01` 和 `part-02` 的根目录，使用 Python 3.13 创建虚拟环境。首次安装依赖需要联网。下面以第二篇为例，若只学习第一篇，将命令中的 `part-02` 换成 `part-01` 即可。

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r part-02/requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab part-02/exercises.ipynb
```

**macOS / Linux**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r part-02/requirements.txt
.venv/bin/python -m jupyterlab part-02/exercises.ipynb
```

在 Notebook 中先运行对应篇的公共准备块，然后可以直接选任一实验，或从头运行全部单元。数据和插图都在仓库中。第二篇不需要 GPU，GloVe 练习也无需另行下载预训练文件。依赖安装完毕后可离线运行。

已经有 Python 环境时也可以直接复制正文中的代码块。[第一篇运行约定](part-01/README.md#setup) · [第二篇运行约定](part-02/README.md#setup) · [第一篇自测](part-01/README.md#review) · [第二篇自测](part-02/README.md#review)

## 系列计划

目前已发布前两篇，共 6 章、35 个实验。各篇的实验编号从 01 开始，章号按全系列连续排列。

| 篇章 | 主题 | 章节 |
| --- | --- | --- |
| [第一篇](part-01/README.md) | 机器学习基础与数据工程 | 01–03 |
| [第二篇](part-02/README.md) | 文本表示与神经网络 | 04–06 |
| 第三篇 | 序列建模、注意力与预训练语言模型 | 07–10 |
| 第四篇 | 大模型训练、参数高效微调与对齐 | 11–13 |
| 第五篇 | 提示工程、检索增强与评测 | 14–16 |
| 第六篇 | 智能体、多模态、对话与推荐 | 17–21 |
| 第七篇 | 模型优化、推理一致性与部署 | 22–24 |
| 第八篇 | 信用卡风控、行情分析与光伏发电预测 | 25–27 |
