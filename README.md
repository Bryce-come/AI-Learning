# AI 学习笔记

**[打开在线学习网站](https://bryce-come.github.io/AI-Learning/)**　在线浏览全部课程，按关键词查找实验与讲义。按 `/` 打开搜索，点图可放大，手机上可从下方目录切换章节。访客进度保存在当前浏览器。

**[打开 132 个在线实验](https://bryce-come.github.io/AI-Learning/labs/)**　无需安装 Python。先试试[修改成绩表并运行](https://bryce-come.github.io/AI-Learning/run/01/01/)或[画一张分布图](https://bryce-come.github.io/AI-Learning/run/01/05/)，数据会自动加载。每题都有实验目的、操作步骤、可定位的代码讲解、预期结果和带提示的思考题。46 道浏览器适配题另附原版代码、两版实跑记录和差异说明。

**[在线答题](https://bryce-come.github.io/AI-Learning/run/01/01/#quiz)**　132 个实验各有一道单选题，提交后显示答案解析。通过[学习进度](https://bryce-come.github.io/AI-Learning/progress/)继续上次实验、查看各章待练的知识点，或打开[错题本](https://bryce-come.github.io/AI-Learning/progress/#mistakes)重做。可从右上角的学员账号导出个人备份。

**[跨设备学习](https://github.com/Bryce-come/AI-Learning/blob/main/website/README.md#sync)**　[打开云端版](https://ai-notes-6fe1288-classroom.firmblossom256.chatgpt.site/)。使用同一个 ChatGPT 账号可同步讲义位置、练习进度、错题和代码。导入访客记录时会保留原件。

**[零基础先读这里](START.md)**　用六个分数学会跑第一段 Python，再用一张单价表读懂矩阵乘法。遇到公式可以回查[数学符号](START.md#notation)和[导数](START.md#slope)。

**[从课程讲义开始读](STUDY.md)**　先看原理、推导和手算案例，再按问题查找项目代码与实验。全课 27 章，每章有独立讲义、图解、章末自测和对应实验。初学可从[第 01 章](part-01/lessons/01.md)顺序阅读。

**[不用装环境，先试 27 道章末自测题](PRACTICE.md)**　每章一题，点开就能核对思路。可以从[为什么 IDF 没变](PRACTICE.md#q04)、[短回答怎样影响梯度](PRACTICE.md#q11)或[光伏评分先开方还是先平均](PRACTICE.md#q27)开始。

**全 8 篇 · 27 章 · 132 个实验**　|　[结课自测](part-08/README.md#exam)　|　[双轮复核记录](REVIEW.md)　|　[如何运行](#run)　|　[打包下载](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)

| 各篇正文 | 实验手册 | 配套数据 |
| --- | --- | --- |
| [第一篇　机器学习基础与数据工程](part-01/README.md) · [分章讲义](STUDY.md#part1) | [16 个实验](part-01/exercises.ipynb) | [7 份练习表](part-01/data/README.md) |
| [第二篇　文本表示与神经网络](part-02/README.md) · [分章讲义](STUDY.md#part2) | [19 个实验](part-02/exercises.ipynb) | [8 份练习表](part-02/data/README.md) |
| [第三篇　序列建模、注意力与预训练语言模型](part-03/README.md) · [分章讲义](STUDY.md#part3) | [18 个实验](part-03/exercises.ipynb) | [4 份数据](part-03/data/README.md) |
| [第四篇　大模型训练、参数高效微调与对齐](part-04/README.md) · [分章讲义](STUDY.md#part4) | [17 个实验](part-04/exercises.ipynb) | [3 份数据](part-04/data/README.md) |
| [第五篇　提示工程、检索增强与可信评测](part-05/README.md) · [分章讲义](STUDY.md#part5) | [14 个实验](part-05/exercises.ipynb) | [5 份数据](part-05/data/README.md) |
| [第六篇　智能体、多模态、对话与推荐](part-06/README.md) · [分章讲义](STUDY.md#part6) | [18 个实验](part-06/exercises.ipynb) | [7 份数据](part-06/data/README.md) |
| [第七篇　模型优化、推理一致性与服务部署](part-07/README.md) · [分章讲义](STUDY.md#part7) | [13 个实验](part-07/exercises.ipynb) | [2 份数据](part-07/data/README.md) |
| [第八篇　综合项目复盘与结课验收](part-08/README.md) · [分章讲义](STUDY.md#part8) | [17 个实验](part-08/exercises.ipynb) | [7 份数据](part-08/data/README.md) |

## 第一篇　机器学习基础与数据工程

把所有样本都判成负类，为什么还有 94% 的准确率？给模型换个计量单位，为什么 45 朵花里有 12 朵会改判？从这两个问题出发，可以直接跳到对应实验，也可以按章阅读。

| 章节 | 关键问题 | 实验入口 |
| --- | --- | --- |
| [01　Python、NumPy、Pandas 与可视化](part-01/lessons/01.md) | 为何 204 行拼回去变成了 212 行？均值和方差各用什么分母？ | [01–05　成绩表的两个分母](part-01/README.md#lab01) |
| [02　回归、分类与聚类如何选型](part-01/lessons/02.md) | 换单位会改变系数排序吗？两种聚类怎样比较？ | [06–10　三套房的最小二乘](part-01/README.md#lab06) |
| [03　特征工程、集成学习与评估陷阱](part-01/lessons/03.md) | 先挑最高分再报告它，会高估多少？如何隔离调参和评估？ | [11–16　训练折内搜索](part-01/README.md#lab11) |

### 按问题查找

- [员工表已经没有空值，为什么还有 4 个 ID 冲突？](part-01/README.md#clean)
- [房价回归标准化前后分数一样，为什么还要调整处理顺序？](part-01/README.md#house)
- [KNN 的票数对了，为什么图上圈出的学生却错了？](part-01/README.md#knn)
- [把花萼长度放大 100 倍，哪些模型改判了？](part-01/README.md#iris)
- [94% 的准确率漏掉了多少正例？](part-01/README.md#threshold)
- [为什么要复核 1,695 条告警，才能找出 89 个正例？](part-01/README.md#projects)
- [光伏预测中的上一行一定是 15 分钟前吗？](part-01/README.md#time)

## 第二篇　文本表示与神经网络

“我喜欢这部电影”和“我不喜欢这部电影”只差一个字。这个字可能在分词、建词表、池化的不同环节失去作用。沿着一条输入查下去，再用手算、数值差分和自动求导核对权重更新。

| 章节 | 关键问题 | 实验入口 |
| --- | --- | --- |
| [04　中文预处理、词袋与 TF-IDF](part-02/lessons/04.md) | 邮件命中 23 个字符片段，垃圾分数为何反而下降？ | [01–05　分词与被过滤的否定词](part-02/README.md#lab01) |
| [05　词向量与句向量](part-02/lessons/05.md) | 模型认出了小猫和小狗，还是只看见了“我”和“和”？ | [06–12　查表、窗口和负采样更新](part-02/README.md#lab06) |
| [06　神经网络的前向、损失与反向传播](part-02/lessons/06.md) | 把同一批短评复制一遍，损失与梯度该怎样变化？ | [13–19　激活值与局部梯度](part-02/README.md#lab13) |

### 按问题查找

- [为什么两封不同的邮件得到完全相同的分类概率？](part-02/README.md#mail)
- [要找三篇相关文档，为什么只返回两篇？](part-02/README.md#search)
- [如何用 18 个词的内积表复算五个英文句子的相似度？](part-02/README.md#glove)
- [问“猫狗是什么”，为什么得到了水果答案？](part-02/README.md#faq)
- [手写反向传播时，为什么不能再对隐藏状态做一次 Tanh？](part-02/README.md#bptt)
- [训练短评全部答对，拿到新评论时又错在哪？](part-02/README.md#generalize)

## 第三篇　序列建模、注意力与预训练语言模型

同一句“我的订单还没到”，情感模型可以读完整句子，生成模型在写“还”时不能偷看“没到”，客服系统还要判断用户是想查状态、问时效，还是申请退款。本篇用三种不同的可见范围，解释为什么相同的一串字会对应完全不同的训练与验收方法。

| 章节 | 关键问题 | 实验入口 |
| --- | --- | --- |
| [07　RNN、LSTM、GRU 与序列任务](part-03/lessons/07.md) | 生成和分类分别该取哪一步？双向模型何时会泄漏？ | [01–06　字符生成的错位检查](part-03/README.md#lab01) |
| [08　手写多头注意力与 Transformer 编码器](part-03/lessons/08.md) | 怎样用张量形状、未来扰动和空行检查注意力？ | [07–10　手算两个键的加权读取](part-03/README.md#lab07) |
| [09　BERT 与 GPT 的训练目标和推理方式](part-03/lessons/09.md) | 同一句话拿来做填空和续写，标签如何移动？ | [11–13　填空、分类和续写的标签表](part-03/README.md#lab11) |
| [10　实体识别与 FAQ 智能问答](part-03/lessons/10.md) | 实体取对了，为什么还会答错问题？ | [14–18　将 BIO 标签对齐子词](part-03/README.md#lab14) |

## 第四篇　大模型训练、参数高效微调与对齐

训练损失下降，可能因为同一道题已经在训练集中出现过，可能因为大量固定模板参与了预测，也可能因为模型真的学会了任务。先拿一条输入追查它在哪些位置贡献损失，再把权重改变量和偏好分数逐个核对。

| 章节 | 关键问题 | 实验入口 |
| --- | --- | --- |
| [11　从训练语料到 Qwen 指令微调](part-04/lessons/11.md) | 如何从原始问答确定真正参与训练的每一个词元？ | [01–07　从记录拆分改为按问题分组](part-04/README.md#lab01) |
| [12　LoRA、PEFT 与全量微调的公平比较](part-04/lessons/12.md) | 低秩增量改动了哪些矩阵，重新加载后还一样吗？ | [08–12　零增量启动时谁先动](part-04/README.md#lab08) |
| [13　SFT、RLHF 与 DPO 的目标差异](part-04/lessons/13.md) | 给两个回答交换标签或改变长度，学习方向怎样变？ | [13–17　从成对偏好训练一个奖励头](part-04/README.md#lab13) |

## 第五篇　提示工程、检索增强与可信评测

数学题的四种回答都很流畅，为什么可能一道也没答对？文档明明在库里，为什么还会引错页？这两类问题都要先找到一个能独立核对的中间结果。我们从一道有矛盾的原题出发，最后交付一条带证据、能停止回答的检索链。

| 章节 | 关键问题 | 实验入口 |
| --- | --- | --- |
| [14　先诊断错误，再选 Prompt、RAG 或微调](part-05/lessons/14.md) | 怎样证明问题出在提示、知识、工具或评测标准？ | [01–04　用整数约束复核答案键](part-05/README.md#lab01) |
| [15　OCR、文本切分与最小 RAG](part-05/lessons/15.md) | 漏了一个小数点、切断一句话和找错页分别在哪里查？ | [05–09　五类识别错误定位](part-05/README.md#lab05) |
| [16　从向量检索到混合检索、知识图谱与 GraphRAG](part-05/lessons/16.md) | 改写、混合检索和关系图各能补回哪种证据？ | [10–14　把召回数和返回数分开调](part-05/README.md#lab10) |

## 第六篇　智能体、多模态、对话与推荐

“已经落子”“文件读过了”“已订餐”都能写成一句自然的回复。怎样知道它们真的发生过？本篇让棋盘、文件字节、会话和观看记录分别给出可核对的证据，再看语言模型能在哪一步帮忙。

| 章节 | 关键问题 | 实验入口 |
| --- | --- | --- |
| [17　工具调用、ReAct 与可复用 Skill](part-06/lessons/17.md) | 一次重试怎样保证只落一子？地图超时时还能做哪些事？ | [01–05　用四条轴判断胜负](part-06/README.md#lab01) |
| [18　CLIP、图文检索与多模态工具](part-06/lessons/18.md) | 为什么图文点积没变，同一标签的概率却变了？ | [06–08　双向检索与行列复核](part-06/README.md#lab06) |
| [19　多模态数据分析助手的故障定位](part-06/lessons/19.md) | 从一条房价记录如何查到视觉消息和最终报告？ | [09–12　同一组数从 CSV 和 XLSX 读入](part-06/README.md#lab09) |
| [20　任务型对话、状态管理与开放域聊天](part-06/lessons/20.md) | 用户改城市、取消或换任务后，该保留什么？ | [13–15　导入语料并核对短句偏差](part-06/README.md#lab13) |
| [21　协同过滤、内容推荐与混合排序](part-06/lessons/21.md) | 怎样算出物品邻居、融合内容分，并按时间验收？ | [16–18　用集合核对矩阵的一格](part-06/README.md#lab16) |

## 第七篇　模型优化、推理一致性与服务部署

课程里有一组值得重做的结果。剪去三成权重，准确率没变，文件没变，推理还慢了。沿这条记录走一遍，先决定该数什么，再证明两个引擎算的是同一件事，最后让调用方能分辨正常、降级与失败。

| 章节 | 关键问题 | 实验入口 |
| --- | --- | --- |
| [22　量化与剪枝的收益怎样验证](part-07/lessons/22.md) | 一个零权重到底省下了多少字节、多少乘加？ | [01–06　把课堂数字换成可解释的差值](part-07/README.md#lab01) |
| [23　PyTorch 到 ONNX 的导出、验算与测速](part-07/lessons/23.md) | 同一个 CNN 换了引擎，批量、输出和速度分别怎么验？ | [07–10　先验图，再验接口](part-07/README.md#lab07) |
| [24　本地大模型、FastAPI 与容器化交付](part-07/lessons/24.md) | 本地模型离线、参数错误和上游超时由谁处理？ | [11–13　用可控上游核对请求契约](part-07/README.md#lab11) |

## 第八篇　综合项目复盘与结课验收

拿到一个结果，先追问它是怎样算出来的。三个项目分别从一列只有 0 和 1 的预测值、一条标为“下一天”的时间窗口和两个不同的电站均分切入。先用留存记录重建事实，再用可以公开复做的小实验验证修复方案。

| 章节 | 关键问题 | 实验入口 |
| --- | --- | --- |
| [25　从信用卡风险评分到可核查的解释](part-08/lessons/25.md) | 类别、概率与解释贡献如何在模型、ONNX 和 API 间对齐？ | [01–05　只用四格计数重建结果](part-08/README.md#lab01) |
| [26　行情分析智能体的数据核验、序列预测与文字解释](part-08/lessons/26.md) | 序列最后一天和目标日期相差几步？融合真的发生了吗？ | [06–09　用日历发现缺口并打印第一条窗口](part-08/README.md#lab06) |
| [27　光伏发电预测的时序特征与业务评分](part-08/lessons/27.md) | 哪些站点和日期参与了均分？怎样发现时间泄漏与单位错误？ | [10–17　从两个分片的汇总恢复资格清单](part-08/README.md#lab10) |

### 结课与项目答辩

- [手写 KNN](part-08/README.md#lab16) 与 [TF-IDF](part-08/README.md#lab17) 都给出了测试输入、异常分支和参考答案。
- [四组口试与项目评分表](part-08/README.md#exam)可用于自测，也可直接用于授课。
- [第七篇示例服务](part-07/service.py)随附 [Dockerfile](part-07/Dockerfile)。服务默认只在本机返回演示响应。

## 下载后怎样找到资料

| 想做什么 | 八篇共用的目录约定 |
| --- | --- |
| 读讲义 | 每篇的 `lessons/` 按全课章号命名，`images/` 存放本篇图解。比如[第 06 章](part-02/lessons/06.md)可以直接翻到[第 07 章](part-03/lessons/07.md) |
| 对照实验 | 每篇的 `README.md` 讲解案例和预期结果，`exercises.ipynb` 用于逐题运行。每篇的实验编号从 01 重新开始 |
| 核对输入和环境 | `data/README.md` 说明数据口径，`images/` 保存配图，`requirements.txt` 列出本篇实验依赖。各章讲义示例统一使用[根目录依赖](requirements-lessons.txt) |
| 检查下载是否完整 | 运行 `python review.py --index` 检查核心目录和章节衔接。详见[复核记录](REVIEW.md) |

<a name="run"></a>

## 运行实验

[分章讲义的示例与运行环境](STUDY.md#run)单独列出，以下命令用于原有实验手册。在 GitHub 上可直接阅读正文与实验手册。想运行代码时，先下载并解压整个仓库，或使用 Git 克隆仓库。进入包含 `part-01` 至 `part-08` 的根目录，使用 Python 3.13 创建虚拟环境。首次安装依赖需要联网。下面以第二篇为例，学习其他篇时，把两条命令里的 `part-02` 换为相应目录名即可。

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

在 Notebook 中先运行对应篇的公共准备块，然后可以直接选任一实验，或从头运行全部单元。数据和插图都在仓库中。全部实验均可使用 CPU，装完依赖后无需再下载权重或申请 API 密钥。建议在独立虚拟环境中一次安装所学篇章的依赖。实验序号在各篇内从 01 重新计数。

课程把原始运行记录、缩小复现实验与设计题分别标注。涉及第三方模型的部分采用固定输入、离线回放或小模型训练。模型的真实生成质量、外部服务与硬件性能需要在相应环境中另测。详见[复核范围与复跑方法](REVIEW.md)。
