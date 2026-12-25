# 第二篇　文本表示与神经网络

[AI 学习笔记](../README.md)　/　[上一篇](../part-01/README.md)　·　[实验手册](exercises.ipynb)　·　[配套数据](data/README.md)　·　[复做与验收](#review)

“我喜欢这部电影”和“我不喜欢这部电影”，只差一个字。把这两句送进同一套程序，有时得到完全相同的特征，有时特征不同，句向量的余弦相似度却仍然是 1。等到训练分类器时，模型还有机会把它们分开吗？

先给出一个可以一路使用的判断。设预处理和编码合起来是函数 $f$，后面的分类器是 $g$。如果 $f(a)=f(b)$，任何只看到这个表示的确定性分类器都会给出 $g(f(a))=g(f(b))$。**当关键差异在上游已经消失时，首先要找到它消失的那一步。** 从这个问题出发，我们会依次检查分词、词表、句向量、模型参数和测试集。

### 先读分章讲义

每章可单独阅读。左列是概念、公式推导和项目解读，右列可跳到本页的代码与实验。

| 章节讲义 | 读完要能回答 | 对照实践 |
| --- | --- | --- |
| [04　中文预处理、词袋与 TF-IDF](lessons/04.md) | 邮件命中 23 个字符片段，垃圾分数为何反而下降？ | [原理与实验](#ch04) |
| [05　词向量与句向量](lessons/05.md) | 模型认出了小猫和小狗，还是只看见了“我”和“和”？ | [原理与实验](#ch05) |
| [06　神经网络的前向、损失与反向传播](lessons/06.md) | 把同一批短评复制一遍，损失与梯度该怎样变化？ | [原理与实验](#ch06) |

<a name="labs"></a>

### 实验导航

[01 分词与被过滤的否定词](#lab01) · [02 从词袋手推 TF-IDF](#lab02) · [03 先拆邮件再建词表](#lab03) · [04 否定、停用词与交叉验证](#lab04) · [05 手写余弦检索](#lab05)

[06 查表、窗口和负采样更新](#lab06) · [07 词对、类比和 PCA](#lab07) · [08 手写 GloVe 小模型](#lab08) · [09 用内积表复算 GloVe 句向量](#lab09) · [10 FastText 子词与未知词](#lab10) · [11 句子池化与 FAQ 拒答](#lab11) · [12 四类文档的聚类与分类](#lab12)

[13 激活值与局部梯度](#lab13) · [14 手写多层感知器](#lab14) · [15 卷积、池化和输入梯度](#lab15) · [16 短评去重、词表和掩码](#lab16) · [17 手写 BPTT 与梯度检查](#lab17) · [18 PyTorch 清梯度、反传、更新](#lab18) · [19 训练短评分类器并回看错例](#lab19)

<a name="setup"></a>

## 使用说明与公共准备

如果想先动手，建议做 **01、03、11、17、18、19** 六个实验。前半段找出信息在哪一步丢失，后半段检查梯度如何传回去。其他实验可以按需插入。每个实验只依赖下方的公共准备，无须依次执行。

1. [下载完整仓库](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)，解压后按[环境说明](../README.md#run)安装 `part-02/requirements.txt`。选择第二篇的实验手册，或在仓库根目录、`part-02` 目录中运行代码。
2. 课堂小表沿用练习的词序和行序。对照实验会改变拟合顺序、停用词、池化或反传公式。复杂模型的数值来自一次固定环境复算，**准确率的分母和失败样本比末位小数更值得复核**。
3. 代码只读取仓库内的八份数据。Word2Vec、GloVe 教学模型和 FastText 都在内存中训练。实验 09 使用原英文作业所需的词间内积表，可离线复算预训练向量的句子相似度。实验 15、18、19 使用 CPU 版 PyTorch 即可。

```python
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import normalize
import jieba

DATA = Path("part-02/data") if Path("part-02/data/contexts.csv").is_file() else Path("data")
assert (DATA / "contexts.csv").is_file(), "请从仓库根目录或 part-02 运行"
jieba.setLogLevel(30)

def read(name):
    return pd.read_csv(DATA / (name + ".csv"), encoding="utf-8-sig")

def unit(x):
    x = np.asarray(x, dtype=float)
    n = np.linalg.norm(x)
    return x / n if n > 1e-12 else np.zeros_like(x)

def corpus():
    return [s.split() for s in read("contexts").tokens]

def vectors(seed=42, sg=1, sample=0):
    from gensim.models import Word2Vec
    return Word2Vec(corpus(), sg=sg, vector_size=50, window=3, min_count=1,
                    epochs=100, workers=1, seed=seed, negative=5, sample=sample).wv

def tiny_batch():
    ids = np.array([[1,2],[2,1],[1,0]])  # T=3, B=2
    X = np.eye(3)[ids][:,:,1:]
    Y = np.eye(2)[[1,0]]
    params = [np.array([[0.6,-0.2],[-0.3,0.5]]),
              np.array([[0.5,-0.3],[0.2,0.4]]), np.array([0.1,-0.1]),
              np.array([[0.2,0.7],[-0.5,0.3]]), np.array([0.,0.])]
    return X, (ids != 0)[:,:,None], Y, params
```

`unit` 只处理单向量，零范数时返回同维零向量，便于批量存放。零向量是否参与排序、分类，仍要在任务层明确决定。`vectors` 让小语料的对照实验共用同一组参数。`tiny_batch` 固定两条长度不等的序列和五组参数，让手写反传与自动求导从同一点出发。后文矩阵按行存样本，$B$ 表示批量大小，$T$ 表示序列步数，$d$ 表示向量维度。

复算使用 Python 3.13、NumPy 2.3.1、Pandas 2.2.3、SciPy 1.15.1、scikit-learn 1.6.1、Matplotlib 3.10.0、jieba 0.42.1、Gensim 4.4.0、PyTorch 2.7.0 CPU。分词词典、线程数和数值库都可能影响结果。图中使用英文短标签，便于没有安装中文字体的环境重画。

---

<a name="ch04"></a>

## 04　中文预处理、词袋与 TF-IDF

**[阅读讲义　中文预处理、词袋与 TF-IDF](lessons/04.md)**

第一篇里，表格已经有“复习时长”和“模拟考分数”两列。一封新邮件却可能写着“你好，下周的会议纪要发你了”。要把它送进分类器，先得决定什么算一列，又该在格子里填什么。分词决定哪些单位可以出现，词表决定哪些单位有列，权重决定这些列的数值。

<a name="tokens"></a>

### 4.1　先给分词器出一道会答错的题

把“我来到北京清华大学”切成“我 / 来到 / 北京 / 清华大学”，适合在一句话中数学校出现几次。搜索系统还希望查“清华”或“大学”时也能命中。两类用途对重叠词的要求不同。

| 模式 | 本例中的关键输出 | 适合验证的目标 |
| --- | --- | --- |
| 精确模式 | 清华大学 | 每个位置沿选定路径切分，便于统计词频 |
| 全模式 | 清华、清华大学、华大、大学 | 枚举词典候选，观察歧义和重叠 |
| 搜索模式 | 清华、华大、大学、清华大学 | 在精确结果上补充较短片段，增加召回机会 |

可以把词典分词想成在字之间画边。若从位置 $i$ 到位置 $j$ 的片段在词典里，就有一条从 $i$ 通到 $j$ 的候选边。每条边给一个词频相关的分数。在简化的独立词假设下，寻找整句概率最大的切分，相当于求

$$
F(i)=\max_{j\in E(i)}\{\log P(s_{i:j})+F(j)\},\qquad F(n)=0.
$$

从末尾反推时，记录每个位置选中了哪条边，再从头走一遍。这个递推解释了为什么提高某个词的频率可能改变整段切分。真实分词器还要处理未登录词、连续英文和数字等情况。加入专有词后，务必用相邻短语做回归测试。

<a name="lab01"></a>

**实验 01　把分词、规范化和向量器放到一起检查。** 用局部分词器添加汽车领域词，避免这次实验改动其他实验使用的全局词典。

```python
import unicodedata

seg = jieba.Tokenizer()
s = "我来到北京清华大学"
print(seg.lcut(s), seg.lcut(s, cut_all=True), seg.lcut_for_search(s))
s = unicodedata.normalize("NFKC", "今天我试驾了问界Ｍ９，它的鸿蒙座舱体验感真不错。")
print(seg.lcut(s))
for word in ["问界M9", "试驾", "鸿蒙座舱", "体验感"]:
    seg.add_word(word, freq=100000)
print(seg.lcut(s))

sentences = ["我 喜欢 这部 电影", "我 不 喜欢 这部 电影"]
for enc in [CountVectorizer(), CountVectorizer(tokenizer=str.split, token_pattern=None)]:
    x = enc.fit_transform(sentences)
    print(enc.get_feature_names_out(), (x[0] != x[1]).nnz)
```

先看“问界Ｍ９”。NFKC 把全角字母数字转换成半角，词典中登记的“问界M9”才容易匹配。本次默认分词出现了“我试 / 驾”和“问界 / M9”。增加四个领域词后变成“我 / 试驾”和完整的“问界M9”“鸿蒙座舱”“体验感”。把数字全部去掉会使 M9 和 M7 难以区分。需要准确回显型号时保留原文，另存用于检索的规范化副本。

再看实验的最后四行。空格已经把“不”单独切出来，默认向量器却只留下“喜欢、电影、这部”，两行不同列数为 **0**。原因是默认的词匹配规则通常要求至少两个连续的单词字符。显式使用 `tokenizer=str.split, token_pattern=None`，差异列数变成 **1**。这里约定输入已按空格分好词。把同一配置直接用于一整句无空格中文，会把整句当成一项。

**实际清洗顺序**可以这样定。

- 先保存原句与样本 ID。把空字符串、缺失字段和清洗后为空分别计数。缺失值直接转字符串可能多出一个高频的 `nan`。
- 根据任务做 Unicode 规范化、英文大小写处理和标点处理。邮件中可将链接、金额替换为统一标记以保留“是否出现”的信号。删除所有标点也可能删掉情绪强度。
- 分词后再用分词结果检查停用词。否定词“不、没、无”、程度词“太、极”和短型号都有机会决定标签。评估停用词表时要回看删掉的词。
- 用相同规则处理训练、验证和线上输入。测试阶段才碰到的产品名不能回填进这次训练的统计词表。若使用预先维护的领域词典，记录版本和适用时间。

<a name="tfidf"></a>

### 4.2　从四句话手算一列权重

课堂上有四条已经分词的短句。先不调用任何模型，按列数一遍。

| 文档 | 文本 | 不好 | 今天 | 天气 | 心情 | 我的 | 真好 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 今天 天气 真好 | 0 | 1 | 1 | 0 | 0 | 1 |
| D2 | 今天 天气 不好 | 1 | 1 | 1 | 0 | 0 | 0 |
| D3 | 我的 心情 真好 | 0 | 0 | 0 | 1 | 1 | 1 |
| D4 | 今天 心情 不好 | 1 | 1 | 0 | 1 | 0 | 0 |

词袋矩阵 $C_{dt}$ 表示文档 $d$ 中词 $t$ 出现的次数。把第一句改成“今天 今天 天气 真好”，第一行的“今天”会变成 2，它的文档频率仍为 3。**词频回答本篇里出现多少次，文档频率回答多少篇里出现过。** 若把整列直接相加当作文档频率，重复用词就会让结果出错，极端时甚至大于文档总数。

采用本篇检索题和向量器共用的平滑约定，自然对数记作 $\log$。

$$
df_t=\sum_{d=1}^N\mathbf 1[C_{dt}>0],\qquad
idf_t=1+\log\frac{N+1}{df_t+1},\qquad
u_{dt}=tf_{dt}\,idf_t,\qquad x_d=\frac{u_d}{\lVert u_d\rVert_2}.
$$

最后一步只对非零行做。分子分母加 1 做平滑，外层加 1 让遍布全文库的词仍保留权重 1。$N=4$ 时，“今天”权重 $1+\log(5/4)=1.2231$，“天气”和“真好”均为 $1+\log(5/3)=1.5108$。“我的”只出现于一篇，权重升到 1.9163。它的信息量在这个小样本里被稀有度抬高了，未必是分类任务最有用的词。

第一句取原始计数作 TF。将三个非零值除以 $\sqrt{1.2231^2+2\times1.5108^2}$ 后，得到约 $(0.4968,0.6137,0.6137)$。同一个词在两篇文档中 IDF 相同，行归一化后的最终权重却可能不同，因为周围词变了。

<a name="lab02"></a>

**实验 02　手写平滑 IDF，逐格对照库实现。**

```python
docs = ["今天 天气 真好", "今天 天气 不好", "我的 心情 真好", "今天 心情 不好"]
bow = CountVectorizer(tokenizer=str.split, token_pattern=None)
C = bow.fit_transform(docs)
df = np.asarray((C > 0).sum(axis=0)).ravel()
idf = 1 + np.log((1 + C.shape[0]) / (1 + df))
X = normalize(C.multiply(idf))
tf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, vocabulary=bow.vocabulary_)
ref = tf.fit_transform(docs)
print(pd.DataFrame({"词": bow.get_feature_names_out(), "df": df, "idf": idf,
                    "第一行": X[0].toarray().ravel()}).round(4))
print(C.shape, C.nnz)
np.testing.assert_allclose(X.toarray(), ref.toarray())

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for ax, A, title in zip(axes, [C.toarray(), X.toarray()], ["Term counts", "TF-IDF after L2 normalization"]):
    ax.imshow(A, cmap="GnBu", vmin=0, vmax=A.max(), aspect="auto")
    for (i,j), value in np.ndenumerate(A):
        ax.text(j, i, f"{value:.2f}" if value else "0", ha="center", va="center",
                color="white" if value > A.max()/2 else "#607080")
    ax.set_xticks(range(6), ["bad","today","weather","mood","my","good"])
    ax.set_yticks(range(4), ["D1","D2","D3","D4"])
    ax.set_title(title)
plt.show()
```

![四句短文本从词袋计数到归一化 TF-IDF 权重的对照](images/tfidf.png)

*图 1　两图列顺序均为不好、今天、天气、心情、我的、真好。左图每个非零计数都是 1，右图第三句的“我的”占了最大的权重。*

#### 三种词频写法何时等价

- 原始计数 $tf=c$ 保留重复信号。相对频率 $tf=c/\sum_j c_j$ 将一行乘以同一个正数。若随后对整行做 L2 归一化，或计算余弦，这个公因子会被约掉。
- 对数词频在 $c>0$ 时取 $1+\log c$，在 $c=0$ 时保留 0。它压低反复堆砌的词，改变了同一行各列的相对比重。例如 10 次对 1 次从 10∶1 变成约 3.30∶1。使用计数做概率估计时，换成相对频率也会改变各篇文档对训练的贡献。
- 词袋把“猫 喜欢 狗”和“狗 喜欢 猫”压成同一行。加入相邻二元组能生成“猫 喜欢”和“狗 喜欢”等列。特征种类会增加，测试时见不到完整短语的机会也会提高。

这个玩具矩阵共有 24 个位置，12 个非零。实际若有 10 万篇文档、5 万个词，稠密 `float64` 矩阵需约 40 GB。压缩稀疏行格式只保存非零值、列号和各行起止位置。检查数据时看 `shape`、`nnz` 和少量切片，实验中的 `toarray()` 只适用于这类小表。

<a name="mail"></a>

### 4.3　邮件分类，为什么两封完全不同的邮件得到同一个结论

[邮件练习](data/mail.csv)混合了英文和中文。10 封邮件中有 6 封标为垃圾邮件，4 封正常。先做两个小检查。Pandas 取多列写 `df[["text", "spam"]]`，单层括号里用逗号会把列名组成一个元组。确认表能读之后，**先分原文，再让训练集决定词表和 IDF**。即使没有读取测试标签，测试词也可能挤掉训练词表里的列。

#### 多项式朴素贝叶斯从哪里得到分数

设类别为 $c$，先验 $\pi_c=N_c/N$。类别 $c$ 的所有文档中，词 $t$ 的计数总和记为 $n_{ct}$，词表大小为 $V$。做加性平滑后

$$
\theta_{ct}=\frac{n_{ct}+\alpha}{\sum_j n_{cj}+\alpha V},\qquad
s_c(x)=\log\pi_c+\sum_t x_t\log\theta_{ct},\qquad
\hat c=\arg\max_c s_c(x).
$$

为什么能把词的贡献加起来？在给定类别、文档长度的条件下，多项式模型把词出现的概率写成与 $\prod_t\theta_{ct}^{x_t}$ 成比例的形式。比较类别时相同的组合系数可以约去。取对数把连乘改成累加，也降低了很多小数相乘下溢的风险。平滑使某个词即使在一个类别中没有出现，也不会让该类概率直接归零。

假设简化词表只有“中奖、会议”。垃圾邮件里两词计数为 $(3,1)$，正常邮件里为 $(0,4)$，先验相等，取 $\alpha=1$。两类的“中奖”概率分别为 $4/6$ 和 $1/6$，只含“中奖”的新邮件在两类间的似然比为 4。加入“会议”后还要乘 $(2/6)/(5/6)$，似然比降至 1.6。可以直接看出哪个词把判定往回拉。

严格的多项式解释从非负整数计数出发。课程实战把 TF-IDF 作为非负的分数输入，同一打分式仍可用，词项总量的意义变成加权频数。不要把带负分量的稠密词向量直接喂给 `MultinomialNB`。若需要以概率做决策，还应在验证数据上检查概率校准。

<a name="lab03"></a>

**实验 03　保留原练习的八二划分和随机种子 0，检查两封留出邮件各有多少有效词。**

```python
from sklearn.naive_bayes import MultinomialNB

data = read("mail")
tr, te = train_test_split(np.arange(len(data)), test_size=0.2, random_state=0)
train, test = data.iloc[tr], data.iloc[te]

def tokenize(s):
    return [w for w in jieba.lcut(s) if re.search(r"\w", w)]

def encoder():
    return TfidfVectorizer(tokenizer=tokenize, token_pattern=None, max_features=50)

model = make_pipeline(encoder(), MultinomialNB(alpha=1))
model.fit(train.text, train.spam)
v = model[0]
all_v = encoder().fit(data.text)  # 只用来检查泄漏
seen = set(v.vocabulary_)
print("训练词表", len(seen), "全表独有", sorted(set(all_v.vocabulary_) - seen))
print("留出行", te, "非零数", v.transform(test.text).getnnz(axis=1))
print("真值", test.spam.to_list(), "预测", model.predict(test.text))
print("先验", np.exp(model[-1].class_log_prior_))
print("未登录输入", model.predict_proba(["星际陀螺xyz987"]))
assert v.transform(["星际陀螺xyz987"]).nnz == 0
```

| 留出行号，从 0 开始 | 内容 | 真实标签 | 非零特征数 | 预测 |
| ---: | --- | --- | ---: | --- |
| 2 | 英文紧急账户提醒 | 垃圾 | 0 | 垃圾 |
| 8 | 周末一起去打球吗？ | 正常 | 0 | 垃圾 |

这次两行都没有命中训练词表。令 $x=0$ 代入上式，所有词项贡献消失，只剩 $\log\pi_c$。训练集 8 封中有 5 封垃圾邮件，分类器给这两封的概率都等于 $[3/8,5/8]$。答对 1 封，模型用到的文本证据却是 **0 封**。即使只看准确率无法察觉这个问题，检查非零列数也能马上定位。

反例 `all_v` 刻意在全体邮件上拟合，词表里多出了 `urgent`、`account`、“周末”等。两次词表的长度都可能是 50，列的含义已不同。测试独有的列也无法凭空教会模型如何区分这两个类别。修正泄漏保证了评估流程，词表覆盖不足仍要靠收集更多样本、改进切词或尝试字符 n-gram 解决。

**迁移到实战。** 先按模板、会话或发件来源检查是否有近重复邮件，再根据新邮件的来源和时间拆分。统计语言、文档长度、零向量率和每类的误报漏报。新系统若遇到零行，可要求补充内容或进入人工复核。想比较词级和字符级特征时，固定同一划分与同一误报预算，避免从这两条记录推出选型结论。

<a name="english"></a>

### 4.4　影评分类，停用词表会怎样影响否定

把问题换到[30 条英文影评](data/reviews_en.csv)。正负样本各 15 条，表达里有 `not great`、`not worth`。如果先删除 `not`，再组合一元和二元词组，分类器就无法在这个位置读到否定关系。顺序很重要，**保留二元组无法恢复分词阶段已经删掉的词**。

训练时用逻辑回归。给二分类的对数几率写成 $w^\top x+b$，每个词组有自己的系数，模型可以为 `great` 和 `not great` 学习不同方向的贡献。但词表中能表示一个短语，与训练数据足以估计这个短语的权重，是两个条件。

<a name="lab04"></a>

**实验 04　复用同一组折，只切换英文停用词。** 这里预先指定两种配置用于教学对照。五折只在 21 条开发样本里做，每折独立拟合词表、IDF 和分类器。

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

d = read("reviews_en")
xt, xv, yt, yv = train_test_split(d.text, d.sentiment, test_size=0.3,
                                  stratify=d.sentiment, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for stop in ["english", None]:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_df=0.9, max_features=1000,
                          stop_words=stop)
    m = make_pipeline(vec, LogisticRegression(solver="liblinear", class_weight="balanced",
                                             random_state=42))
    scores = cross_val_score(m, xt, yt, cv=cv)
    m.fit(xt, yt)
    print(stop, vec.build_analyzer()("not great"), scores, scores.mean())
    print("留出正确", int((m.predict(xv) == yv).sum()), "共", len(yv),
          "零行", int((vec.transform(xv).getnnz(axis=1) == 0).sum()))
```

| 处理 | 分析器如何处理 `not great` | 五折准确率均值 | 9 条留出中全零 | 留出答对 |
| --- | --- | ---: | ---: | ---: |
| 英文停用词表 | great | 0.39 | 5 | 5 |
| 保留所有词 | not、great、not great | 0.34 | 3 | 4 |

保留否定之后，留出集中少了两个零向量，却少答对了一条。检查 `build_analyzer()` 验证的是分词器是否保留了信息。具体列是否进入词表，还要看训练文本和 `min_df`、`max_df`、`max_features`。有些新命中的词可能毫无区分度。每个验证折只有 4 或 5 条，错一条就差 20 或 25 个百分点，不适合据此认定应该删掉否定词。

要验证否定识别，补一组成对的测试，例如 `good / not good`、`bad / not bad`，再加入转折、双重否定。分别看特征差异、预测分数变化方向、最终标签和零行比例。选定管线后用新的留出数据评估。仅报告折均值加减两倍折间标准差，不能直接当成独立样本的 95% 置信区间。

<a name="search"></a>

### 4.5　结课手写题，同一套表示如何改做检索

分类任务要为每篇文档预测标签。检索任务给定一个查询，需要返回相关文档的编号、分数和证据。两者都要把新文本投影到**已经固定的坐标系**。检索建库时可以使用本来就允许搜索的整批文档，评测查询不参与建词表。给每个查询另做 `fit_transform` 会生成新的列顺序和 IDF，就算矩阵形状凑巧一样，点积也失去意义。

$$
\cos(q,d)=\frac{q^\top d}{\lVert q\rVert_2\lVert d\rVert_2},\qquad
s=D\hat q\quad\text{当文档各行和查询都已归一化时}.
$$

余弦对任意非零实向量的范围是 $[-1,1]$，由柯西不等式可知绝对值不会超过 1。本节 TF-IDF 的各项非负，所以得分落在 $[0,1]$。换成稠密词向量，负值可能出现。零向量没有方向，公式的分母为 0。程序用 0 占位，再过滤无证据候选。

<a name="lab05"></a>

**实验 05　对[四篇短文](data/search.csv)手写建库、编码与稳定排序，再对照库计算的全部得分。** 数据已分好词，输入查询也按空格切分。本题把第四条的余弦范围写成一般向量的范围。

```python
from collections import Counter

d = read("search")
tokens = [s.split() for s in d.tokens]
vocab = sorted({w for row in tokens for w in row})
df = Counter(w for row in tokens for w in set(row))
idf = np.array([1 + np.log((len(tokens)+1)/(df[w]+1)) for w in vocab])

def encode(words):
    counts = Counter(words)
    tf = np.array([counts[w] for w in vocab], dtype=float)
    return unit(tf / max(tf.sum(), 1) * idf)

D = np.stack([encode(row) for row in tokens])

def retrieve(query, k=3):
    scores = D @ encode(query.split())
    hits = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
    return [(d.id[i], round(float(scores[i]), 4)) for i in hits[:max(0, k)]]

q = "文本 检索 常用 什么 特征 方法"
print(retrieve(q), retrieve(""), retrieve("陀螺"), retrieve(q, 0))
vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
ref = vec.fit_transform(d.tokens)
np.testing.assert_allclose(D @ encode(q.split()), (ref @ vec.transform([q]).T).toarray().ravel())
assert retrieve(q)[0][0] == "D3" and retrieve("陀螺") == []
```

查询为“文本 检索 常用 什么 特征 方法”。“什么”不在词表，另外五项可用于检索。D3 同时包含这五项，得分约 **0.6044**。D2 只共享“文本”，约 **0.0877**。其余两篇与查询没有重合。即使传入 `k=3`，也只返回两篇。若直接取排序后的前三名，第三条很可能只是零分并列中的一条。

逐行核对程序有三个关键动作。

1. `set(row)` 先把一篇中的重复词折叠，保证统计的是 DF。建词表用排序，保存索引时应将词序、IDF、规范化规则及文档 ID 一起保存。
2. `Counter` 统计的是查询词频。只遍历固定词表，未知词被忽略。对本题的非零行，相对 TF 在 L2 归一化后与直接使用计数一致。空串、全未知词和 `k=0` 都要有明确行为。
3. 只在本题的非负稀疏分数上过滤零分。平分保留原始文档顺序。对大库可采用稀疏矩阵乘法、倒排索引或先选候选再局部排序。无须为每个查询重算所有文档向量。

**怎样验收检索。** 若人工指定这个查询唯一相关的是 D3，首位命中，倒数排名为 1。把“检索”换成“搜索”、把“文本”换成“文章”再试，观察词面重合如何改变。拿一组查询时，可用 Recall@K 看相关文档找回了多少，用 MRR 看第一条相关文档排得多靠前。无答案查询另报误返回比例。没有人工相关性标注时，余弦高低仍只是模型信号。

> **第 04 章复做**　对每条输入记录原文、切词、词表命中数、非零列、预测或检索结果。若一条错误记录在分词时就删掉了关键字，先修分词。若词还在却整行全零，检查词表版本和覆盖。若编码正确但预测错误，再看分类器、排序和阈值。

[回到运行约定](#setup) · [进入第 05 章](#ch05)

---

<a name="ch05"></a>

## 05　词向量与句向量

**[阅读讲义　词向量与句向量](lessons/05.md)**

检索题里的“搜索”和“检索”即使含义接近，在词袋里也占两列。能否从它们各自周围出现过的词，学出相近的表示？这就是分布式表示的一个出发点。若“苹果”和“香蕉”都出现在“吃”和“水果”旁边，它们可以共享某些特征。反过来，“上涨”和“下跌”也常出现在相似环境里。**上下文相似可以反映话题、搭配或句法关系，不一定表示两个词可以互换。**

<a name="sgns"></a>

### 5.1　从六个独热向量到一笔真实更新

词向量作业第一题的词表是“猫、狗、苹果、香蕉、学习、快乐”。把单位矩阵第 $i$ 行 $e_i$ 分给第 $i$ 个词。不同词的点积为零，各行范数都是 1。因此猫和狗、猫和苹果、苹果和香蕉的独热余弦全部为 0。

引入可训练表 $E\in\mathbb R^{V\times d}$ 后，$e_i^\top E$ 就是选出第 $i$ 行，实际中可直接用整数 ID 查表。对同一个词反复查表得到同一个向量。将梯度传回时，若一个词在批次里重复出现，来自各位置的梯度要在同一行累加。后面手写 GloVe 时会碰到这个问题。

#### 窗口决定训练样本

以“我 喜欢 猫 和 狗”为例，取半径 2，中心词为“猫”。

- **CBOW** 用上下文“我、喜欢、和、狗”预测中心词。若取上下文均值 $h=\frac{1}{|C|}\sum_{w\in C}v_w$，这四个词共同产生一个预测。采用简单平均时，交换上下文内的词序不改变 $h$。
- **Skip-gram** 用“猫”分别预测四个上下文词，产生四对正样本。半径小通常更强调局部搭配。半径大时更多同话题词会被当成邻居。句子边界、动态窗口和高频词采样都会改变实际训练对数，不能把每个中心都固定算成 $2r$ 对。

设中心向量为 $v_w$，候选上下文向量为 $u_c$。两张表承担输入和输出两个角色。全词表 Softmax 给出

$$
P(c\mid w)=\frac{\exp(u_c^\top v_w)}
{\sum_{j=1}^V\exp(u_j^\top v_w)}.
$$

当词表很大，每对样本都计算所有候选的分母很贵。负采样把训练任务改成识别“这对词来自真实上下文还是从噪声分布抽取”。每个正样本配 $K$ 个负样本，常见噪声分布与词频的 $3/4$ 次方成比例，使高频词仍常被采到，又减轻其支配程度。简单形式的单对损失为

$$
L=-\log\sigma(u_c^\top v_w)
-\sum_{j=1}^K\log\sigma(-u_{n_j}^\top v_w).
$$

令上下文矩阵 $U$ 的每一行是一个候选，二元目标为 $y$，打分 $z=Uv$，误差 $\delta=\sigma(z)-y$。链式法则给出

$$
\nabla_v L=U^\top\delta,\qquad
\nabla_U L=\delta v^\top.
$$

正例的误差为负，梯度下降会推动点积上升。负例的误差为正，更新方向相反。这些二元分数没有加起来等于 1 的约束，不能拿它们直接当作完整词表上的生成概率。

<a name="lab06"></a>

**实验 06　手写一次正样本和两个负样本的更新。** 前半段验证独热与查表，后半段用二维向量把每个数都保留下来。上下文矩阵是为手算指定的初值。

```python
words = ["猫", "狗", "苹果", "香蕉", "学习", "快乐"]
I = np.eye(len(words))
print("独热余弦", I[0] @ I[1], I[0] @ I[2])
E = np.arange(18).reshape(6, 3)
np.testing.assert_equal(I[2] @ E, E[2])
row = corpus()[0]
w = 2
ctx = [t for i, t in enumerate(row) if 0 < abs(i-w) <= 2]
print("CBOW", ctx, "->", row[w])
print("Skip-gram", [(row[w], t) for t in ctx])

v = np.array([0.6, -0.2])
U = np.array([[0.5, 0.1], [-0.3, 0.4], [0.2, -0.6]])
y = np.array([1., 0., 0.])
def logloss(v, U):
    z = U @ v
    return np.sum(np.logaddexp(0, z) - y*z)
err = 1 / (1 + np.exp(-(U @ v))) - y
dv, dU = U.T @ err, np.outer(err, v)
print(err, dv, logloss(v, U), logloss(v-0.1*dv, U-0.1*dU))
```

这里 $v=(0.6,-0.2)$，第一行打分为 $0.5\times0.6+0.1\times(-0.2)=0.28$，Sigmoid 约 0.5695，正样本误差为 −0.4305。三行误差约为 $(-0.4305,0.4354,0.5597)$，中心向量梯度约为 $(-0.2339,-0.2047)$。步长 0.1 时，中心向量变成约 $(0.6234,-0.1795)$，同时更新输出向量，损失从 1.9548 下降到 1.9172。

`np.logaddexp(0,z)-y*z` 是二元交叉熵的稳定写法。先保存两组梯度，再一起更新。若先改了中心向量，再用它算同一个批次输出表的梯度，两个梯度就对应不同参数点。

<a name="word2vec"></a>

### 5.2　Word2Vec 作业，为什么“猫”和“苹果”也能这么像

[原练习语料](data/contexts.csv)共有 11 句、48 次词出现、30 个不同词。作业要求用 Skip-gram 训练，维度 50，窗口 3，最低词频 1，迭代 100 轮，随机种子 42。这里保留这些参数，将并行工作线程设为 1，并额外对照高频词降采样与不同随机种子。

<a name="lab07"></a>

**实验 07　先看四组词对，再做类比，最后画投影。** 类比题设“猫对应狗，苹果对应什么”，查询方向取 $v_{\rm dog}-v_{\rm cat}+v_{\rm apple}$。手写版本对相加前的词向量保留原长度，合成后再归一化，并从候选中排除三个输入词。

```python
from sklearn.decomposition import PCA

pairs = [("猫","狗"), ("苹果","香蕉"), ("学习","快乐"), ("猫","苹果")]
for s in [0.001, 0]:
    probe = vectors(sample=s)
    print("sample", s, [round(float(probe.similarity(a,b)), 3) for a,b in pairs])
for seed in [42, 7, 91]:
    wv = vectors(seed)
    print(seed, [round(float(wv.similarity(a,b)), 3) for a,b in pairs])
    a, b, c = "猫", "狗", "苹果"
    q = unit(wv[b] - wv[a] + wv[c])
    candidates = [w for w in wv.index_to_key if w not in (a,b,c)]
    top = sorted(candidates, key=lambda w: -unit(wv[w]) @ q)
    print("类比前三", top[:3])

wv = vectors()
pca = PCA(n_components=2)
coords = pca.fit_transform(wv.vectors)
print("前两轴方差占比", pca.explained_variance_ratio_.sum())
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(*coords.T, color="#afbec6")
for token, label in zip(["猫","狗","苹果","香蕉","学习","快乐"],
                        ["cat","dog","apple","banana","study","happy"]):
    x, y = coords[wv.key_to_index[token]]
    ax.scatter(x, y, color="#006965")
    ax.annotate(label, (x,y), xytext=(4,5), textcoords="offset points")
ax.set(xlabel="PC 1", ylabel="PC 2", title="Skip-gram  |  11 sentences, 30 tokens in the vocabulary")
plt.show()
```

| 训练条件 | 猫 / 狗 | 苹果 / 香蕉 | 学习 / 快乐 | 猫 / 苹果 | 类比首位 |
| --- | ---: | ---: | ---: | ---: | --- |
| 种子 42，`sample=0.001` | −0.220 | 0.111 | −0.151 | −0.054 | 本轮只查词对 |
| 种子 42，关闭降采样 | 0.961 | 0.977 | 0.940 | 0.949 | 吃 |
| 种子 7，关闭降采样 | 0.963 | 0.983 | 0.939 | 0.963 | 吃 |
| 种子 91，关闭降采样 | 0.971 | 0.980 | 0.957 | 0.973 | 香蕉 |

词表只出现 48 次词，即使某词只出现一次，经验频率也在 2% 左右。面对这种极小语料，高频词降采样可能连不少罕见词都跳过，实际正样本很少。关掉降采样后，这次四对词的方向都很接近。只汇报“苹果和香蕉相似度 0.977”容易让人以为结构已经可靠，加入“猫和苹果”这组对照，就会发现区分能力有限。

类比计算还隐含一个假设，两个词对的关系可以用相近的位移表示。猫与狗、苹果与香蕉都是同类对象，却缺少明确的有向关系。在这种题上，某个种子恰好产生期望词也不能证明学出了稳定规律。可改成有明确对应的多个关系组，预先指定正确候选，记录词表覆盖率、Top-1、Top-5 与随机种子间变化。

![小语料中 30 个词的 PCA 投影，六个标注词用于对照](images/pca.png)

*图 2　绿色依次标出猫、狗、苹果、香蕉、学习、快乐的英文释义。所有点使用同一个投影，原始训练词仍为中文。*

PCA 先按列中心化，再寻找使投影方差最大的正交方向。这次前两轴解释约 72.1% 的样本方差。图上“猫”和“狗”相距较远，同时原空间余弦却有 0.961，两项可以同时成立。中心化改变了计算角度的原点，压缩又丢掉了维度，平面欧氏距离也不同于原空间余弦。做 t-SNE 时同样应把二维图用于发现待查样本，再回到原向量上验证。不要根据两张分别拟合的投影比较坐标位移。

<a name="glove"></a>

### 5.3　GloVe，从窗口事件到全局共现

Skip-gram 逐个学习窗口中出现的词对。GloVe 先把整批语料中的邻接事件累积为共现矩阵。两者都从上下文获取信息，差别在于怎样组织统计量、定义训练目标。

设 $X_{ij}$ 为中心词 $i$ 与上下文词 $j$ 的共现量。若半径 2，距离 1 记 1，距离 2 记 0.5，那么第一句“我 喜欢 猫 和 狗”给 $X_{\text{我},\text{喜欢}}$ 增加 1，给 $X_{\text{我},\text{猫}}$ 增加 0.5。第七句“我 喜欢 学习 编程”又给前一项增加 1。下面的代码统计两个方向，不把同一位置和自己配对。

为什么考虑对数？若某上下文 $k$ 在词 $i$ 和词 $j$ 附近出现的条件概率不同，$\log(P(k\mid i)/P(k\mid j))$ 就把相对倍数写成两项之差。用向量点积拟合对数共现，再让偏置吸收部分词频差异，可以把这种关系近似表示成向量差与上下文向量的点积。

$$
J=\frac12\sum_{X_{ij}>0}f(X_{ij})
\left(u_i^\top v_j+a_i+b_j-\log X_{ij}\right)^2,
\qquad
f(x)=\min\{1,(x/x_{\max})^\alpha\}.
$$

零项不取对数。权重函数让很少出现的词对贡献较小，同时使常见项的单项权重封顶。若括号内残差为 $r_{ij}$，则该项对 $u_i$ 的梯度为 $f(X_{ij})r_{ij}v_j$，对 $a_i$ 的梯度为 $f(X_{ij})r_{ij}$。每个词参与多项，梯度要累加。

<a name="lab08"></a>

**实验 08　训练一个可直接查看共现次数的八维小模型。** 为了让小计数也参与学习，用 $x_{\max}=2$、$\alpha=0.75$ 和整批梯度下降。该实现用于检查目标函数，与下面英文预训练表分开解读。

```python
rows = corpus()
v = {w:i for i,w in enumerate(sorted({t for r in rows for t in r}))}
C = np.zeros((len(v), len(v)))
for row in rows:
    for i, a in enumerate(row):
        for j, b in enumerate(row):
            if 0 < abs(i-j) <= 2:
                C[v[a], v[b]] += 1/abs(i-j)
i, j = np.nonzero(C)
x = C[i,j]
weight = np.minimum(1, (x/2)**0.75)
rng = np.random.default_rng(42)
U, V = rng.normal(0, 0.1, size=(2, len(v), 8))
a, b = np.zeros((2, len(v)))
for step in range(301):
    err = (U[i]*V[j]).sum(1) + a[i] + b[j] - np.log(x)
    if step in [0, 100, 300]:
        print(step, 0.5*np.sum(weight*err**2))
    if step == 300:
        break
    g = weight * err
    du, dv = g[:,None]*V[j], g[:,None]*U[i]
    for p, idx, grad in [(U,i,du), (V,j,dv), (a,i,g), (b,j,g)]:
        np.add.at(p, idx, -0.05*grad)
E = U + V
print(len(x), C[v["我"],v["喜欢"]], C[v["我"],v["猫"]], E.shape)
```

这次有 120 个非零有向共现项。“我 / 喜欢”累积为 2，“我 / 猫”为 0.5。第 0、100、300 步的目标值分别约为 4.5162、0.1994、0.0026。优化能把观察到的共现拟合得很好，未见过的语义关系仍然需要外部检验。

检查最后的 `np.add.at`。假设同一个中心词和三个上下文相连，行号数组中会有三个相同下标。NumPy 高级索引配合 `p[idx] -= grad` 可能先创建临时副本，再把重复下标写回，造成贡献丢失。`np.add.at` 对每次出现的下标执行累加。课堂版只保留 30 个词，可以直接建密集共现表。词表上百万时，通常需分批统计实际出现的词对。

#### 从单词向量到英语句子的余弦

英文补全题要求从 GloVe 6B 的 100 维词表查词、跳过词表外单词、沿词轴求均值，再比较句子。假设五个句子总共用到 18 个不同单词，实际只需要它们的两两内积，就能复算这个任务。

设词矩阵 $E$ 为 $18\times100$，第 $s$ 句的权重行 $A_s$ 按词频计数后除以有效词总数。句向量组成矩阵 $M=AE$，于是

$$
G=EE^\top,\qquad K=MM^\top=AGA^\top,\qquad
S_{ij}=\frac{K_{ij}}{\sqrt{K_{ii}K_{jj}}}.
$$

所以只需保存 $18\times18$ 的内积矩阵 $G$。本节提供的[词间内积表](data/glove_gram.csv)由课程所用 GloVe 6B 100d 文件直接计算，五句的结果另用原始向量逐句平均核对。读者无需加载完整预训练文件。若改成超出这 18 个词的句子，表中没有相应信息，不能用它推断新词向量。

<a name="lab09"></a>

**实验 09　用内积表重做 GloVe 补全题。** 当前五句的每个词都在表里。扩展时若某一行全未命中，要在除法前返回“无有效词”，并将该行排除出可比较集合。

```python
G = read("glove_gram").set_index("token")
assert list(G.index) == list(G.columns)
sent = ["natural language processing", "machine learning models",
        "i love to learn nlp", "apple stock price is high", "i like to eat apple"]
A = np.array([[s.split().count(w) for w in G.columns] for s in sent], dtype=float)
A /= A.sum(axis=1, keepdims=True)
K = A @ G.to_numpy() @ A.T
norms = np.sqrt(np.diag(K))
S = K / np.outer(norms, norms)
print(S.round(4))
np.testing.assert_allclose(S[[0,0,3],[1,2,4]], [0.649757,0.561590,0.749982], atol=1e-6)
```

| 句子 A | 句子 B | 余弦 |
| --- | --- | ---: |
| natural language processing | machine learning models | 0.6498 |
| natural language processing | i love to learn nlp | 0.5616 |
| apple stock price is high | i like to eat apple | 0.7500 |

第三对里一个 apple 涉及股票，一个涉及水果。静态查表只提供一行 apple，均值向量依赖其他单词来区分上下文。较高分数不能证明两句谈论同一件事。再看矩阵中第三句和第五句，得分约 0.8867。它们都含常见的 i 和 to，最好进一步做去掉共享词后的对照，不能把相似度全部归因于某个单词。

**实现细节。** 若手头只有由查表得到的 $m\times d$ 矩阵，`mean(axis=0)` 得到长度 $d$ 的句向量。`axis=1` 则得到 $m$ 个词各自的分量平均值，句长一变维度也会变。调用二维批量相似度接口时单句要保留样本维。用 `KeyedVectors` 可直接按词取行，完整的 Word2Vec 模型则使用 `model.wv`。检查空句时看有效词数和范数，零向量仍是一个数组，`is not None` 不足以检查它是否具有方向。

<a name="subword"></a>

### 5.4　FastText，查得到向量和认识这个词有什么区别

假设词表里有 learn、learning，但没有 learners。按整词查表时，learners 没有独立行。FastText 把词拆成带边界的字符 n-gram，例如在 `<learn>` 中能看到 `<le`、`lea`、`ear`、`arn`、`rn>` 等三元片段。词内的一部分拼写会被不同单词共享。

设 $G(w)$ 为词的子词片段集合，$h(g)$ 表示把一个片段映射到有限的桶编号。可用下面的示意式理解一个已登录词的表示，具体求和或平均的尺度由实现决定。

$$
v(w)\ \propto\ u_w+\sum_{g\in G(w)}z_{h(g)}.
$$

未登录词没有整词项，仍可能由子词合成。片段重合可以帮助词形变化丰富的语言。桶数有限时不同片段可能共享一个位置，罕见新词的表示也可能主要来自无关片段。中文里更要注意，若上游已把一个专有词拆散，传给 FastText 的字符串也随之改变了。

<a name="lab10"></a>

**实验 10　对照已登录词、派生词和无意义字符串。** 沿用英文词向量训练练习的五句话。为控制内存，维度与哈希桶规模都缩小。

```python
from gensim.models import FastText

en = ["natural language processing is fascinating", "word embeddings capture semantic meaning",
      "king queen man woman royalty", "similar words have close vectors",
      "machine learning models learn patterns"]
ft = FastText([s.split() for s in en], vector_size=32, min_count=1, seed=42, workers=1,
              epochs=50, min_n=3, max_n=6, bucket=5000, sample=0).wv
for token in ["learn", "learners", "qzxqzx"]:
    x = ft.get_vector(token)
    print(token, token in ft.key_to_index, token in ft, x.shape, round(float(unit(x) @ unit(ft["learn"])), 3))
print("子词桶占用字节", ft.vectors_ngrams.nbytes)
```

| 输入 | 是否出现在整词词表 | 本次能否取向量 | 与 learn 的余弦 |
| --- | --- | --- | ---: |
| learn | 是 | 能 | 1.000 |
| learners | 否 | 能 | 0.781 |
| qzxqzx | 否 | 能 | 0.255 |

`token in ft.key_to_index` 检查整词词表，`token in ft` 在这种模型上还可能包含可合成的词。把后者当成训练语料覆盖率，几乎看不出未知词问题。建议分别统计整词命中、仅子词合成、无有效向量三类比例，再按类别检查错误率。

**为什么五句话也可能生成一个很大的模型文件？** 子词表的主要空间约为桶数乘维度再乘每个分量的字节数。本次 $5000\times32\times4=640000$ 字节。若使用 200 万个桶、100 维单精度，单张表就约 8 亿字节。排查磁盘和内存时要同时看词表大小与桶数。减少桶数会增加碰撞，不能只看节省了多少空间。

<a name="faq"></a>

### 5.5　平均池化和问答匹配，追查一次自信的误答

用有效词集合的下标 $I_s$ 表示能查到向量的**位置**，重复出现的词可以贡献多次。句向量与查询覆盖率可写为

$$
m_s=\frac{\sum_{i\in I_s}\alpha_i v_{w_i}}{\sum_{i\in I_s}\alpha_i},\qquad
q_s=\frac{m_s}{\lVert m_s\rVert_2},\qquad
\mathrm{coverage}(s)=\frac{|I_s|}{|s|}.
$$

普通平均令 $\alpha_i=1$，加权平均可取训练语料中的 IDF。分母为零、空句、均值向量近似相消时要单独处理。先逐词归一化再平均，会减少长向量的影响。先平均再归一化则保留词向量原长度对方向的贡献。训练与查询端要采用同一约定。

<a name="lab11"></a>

**实验 11　先做作业要求的前三句相似度矩阵，再进入[四条 FAQ](data/faq.csv)。** 输入问句与候选问题用同一套分词规则。答复文本仅用于返回。阈值 0.65 与后面的分差 0.02 用于演示，未通过独立数据校准。

```python
wv = vectors()
def pool(tokens):
    good = [wv[w] for w in tokens if w in wv.key_to_index]
    x = np.mean(good, axis=0) if good else np.zeros(wv.vector_size)
    return unit(x), len(good)/max(len(tokens), 1)

M = np.stack([pool(row)[0] for row in corpus()[:3]])
print((M @ M.T).round(3))
for a, b in [("我 喜欢 这部 电影","我 不 喜欢 这部 电影"), ("猫 喜欢 狗","狗 喜欢 猫")]:
    x, cx = pool(a.split())
    y, cy = pool(b.split())
    print(round(float(x @ y),3), cx, cy)

faq = read("faq")
Q = np.stack([pool(jieba.lcut(s))[0] for s in faq.question])
def answer(text, threshold=0.65):
    q, coverage = pool(jieba.lcut(text))
    scores = Q @ q
    idx = int(np.argmax(scores))
    if not q.any() or not Q[idx].any() or scores[idx] < threshold:
        return "没有足够证据", coverage
    return faq.answer[idx], coverage
for q in ["怎么学习", "吃什么水果好", "猫狗是什么", "量子隧穿", ""]:
    print(q, answer(q))
assert not pool(["量子隧穿"])[0].any()
print("各问句覆盖率", [round(pool(jieba.lcut(s))[1], 2) for s in faq.question])
scores = Q @ pool(jieba.lcut("猫狗是什么"))[0]
print("四项得分", scores.round(4))
best, second = np.sort(scores)[-2:][::-1]
print("需要澄清" if best-second < 0.02 else "可继续核对候选")
```

前三句的矩阵为

$$
\begin{pmatrix}
1 & 0.843 & 0.985\\
0.843 & 1 & 0.875\\
0.985 & 0.875 & 1
\end{pmatrix}.
$$

矩阵对称，每条非零句向量与自身的余弦为 1。若对角线出现 0，先查这句是否完全没有向量。若出现大于 1 很多的数，检查是算了点积还是忘记沿行归一化。

#### 两次相似度都等于 1，原因却不同

| 句对 | 词表覆盖率 | 为什么得到相同方向 | 如何做对照 |
| --- | --- | --- | --- |
| 我喜欢这部电影 / 我不喜欢这部电影 | 2/4 与 2/5 | “不、这部、电影”都没进 11 句的词表，两边仅剩“我、喜欢” | 扩充训练词表，再看向量变化与最终情感分类 |
| 猫喜欢狗 / 狗喜欢猫 | 都是 3/3 | 词全部保留，但求和满足交换律，顺序丢失 | 加入相邻二元组，或改用保留次序的编码器 |

第一组在实验 01 曾因默认匹配规则丢掉“不”，这次分词已经保留了它，障碍换成了词表覆盖。第二组即使用再大的静态词表，只要是与位置无关的同权平均，交换顺序仍会得到同一个向量。只按词项本身设定的 IDF 权重也无法消除这种对称性。

#### “猫狗是什么”为什么匹配到水果

这次分词结果为“猫 / 狗 / 是 / 什么”，其中三个词有向量。逐条查候选，比只看最后的答案更有帮助。

| 候选问题 | 有效内容 | 匹配分数 |
| --- | --- | ---: |
| 什么是宠物 | 是、宠物 | 0.9506 |
| 什么水果好 | 水果 | **0.9571** |
| 如何学习 | 学习 | 0.9379 |
| 怎样开心 | 无 | 0 |

模型给宠物和水果的分数都很高，水果只领先约 0.0065。看似自信的错误与实验 07 观察到的高相似度背景吻合。单设 0.65 的门槛挡不住误答。可以在排序前剔除无向量候选，分数不足直接拒答，前两名过近时请求澄清。实验末尾演示了如何专门拦截这个小分差。生产中要另备同义改写、易混问题和无答案查询集，根据误答代价、拒答率和正确覆盖率选择阈值。

若沿用“当前最佳分数初始化为 −1，只要更高就覆盖答案”的写法，遇到未知查询时四条可能全为 0，第一条恰好胜出。空输入和“量子隧穿”在本例必须返回“没有足够证据”。还要从知识库端排查“怎样开心”这种全零条目，否则用户怎么换说法都无法正常召回它。

#### 什么时候需要换一种句子表示

| 方法 | 保留的信息 | 仍需核查 |
| --- | --- | --- |
| TF-IDF、字符 n-gram | 型号、专名、局部词序等可解释线索 | 同义改写是否丢失，短查询是否全零 |
| 静态均值或加权均值 | 高频搭配与整体话题，计算便宜 | 否定、角色交换、多义词、覆盖率 |
| Doc2Vec | 训练时学习文档向量。PV-DM 用文档和上下文预测词，PV-DBOW 用文档向量预测词 | 新文档需要推断向量，推断次数与随机性影响结果 |
| 上下文编码器 | 同一个词在不同上下文可以有不同表示 | 词级表示怎样汇成句向量，模型是否用相似度目标训练过 |

最后一类模型常用首标记表示或对有效位置做带掩码的均值池化。直接取通用预训练模型的首标记并不能保证余弦适合问答检索。比较方案时保留同一批候选和困难负例，另外报告每条查询的延迟与所需存储。

<a name="topics"></a>

### 5.6　综合实战，给文档分组和预测新文档是两个实验

[文本分析小项目](data/topics.csv)有科技、教育、健康、环境四类短句，每类 4 条。若问题是描述现有 16 条文档，可以用全部文档学表示再聚类。若问题是判断新文档的类别，必须把“训练词向量”也放进开发数据的边界。即使 Word2Vec 不使用标签，先在全体文档上拟合也会提前看到留出词。

<a name="lab12"></a>

**实验 12　同一张表走两条路径。** 保留长度大于 1 的词，便于复现原项目的词表稀疏问题。这个过滤条件不宜直接挪到上节的情感任务中。

```python
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.linear_model import LogisticRegression

d = read("topics")
docs = [[w for w in jieba.lcut(s) if len(w)>1] for s in d.text]
def fit_words(indices):
    return Word2Vec([docs[i] for i in indices], sg=1, vector_size=50, window=3,
                    seed=42, workers=1, min_count=1, sample=0, epochs=50).wv
def embed(indices, wv):
    def one(row):
        found = [wv[w] for w in row if w in wv.key_to_index]
        return unit(np.mean(found, axis=0)) if found else np.zeros(wv.vector_size)
    return np.stack([one(docs[i]) for i in indices])

idx = np.arange(len(d))
D = embed(idx, fit_words(idx))
labels = KMeans(4, n_init=10, random_state=42).fit_predict(D)
print(pd.crosstab(d.topic, labels), adjusted_rand_score(d.topic, labels))
tr, te = train_test_split(idx, test_size=4, stratify=d.topic, random_state=42)
wv = fit_words(tr)
A, B = embed(tr, wv), embed(te, wv)
valid = np.linalg.norm(B, axis=1) > 0
clf = LogisticRegression(max_iter=1000).fit(A, d.topic.iloc[tr])
print(pd.DataFrame({"原句":d.text.iloc[te], "有效":valid, "真值":d.topic.iloc[te],
                    "结果":np.where(valid, clf.predict(B), "拒判")}))
```

聚类时用交叉表逐簇核对主题，调整兰德指数约为 0.011。簇号可以互换，不能直接用 `labels == 人工类别编号` 算准确率。最大簇混有 13 条短句。对归一化向量 $u,v$，有 $\lVert u-v\rVert^2=2-2u^\top v$，所以单位向量之间的欧氏距离和余弦有一致的近邻排序。但普通 K-Means 的质心是均值，长度未必为 1，不能直接等同于每轮归一化中心的球面聚类。

再看分层留出的四条短句。

| 留出文本 | 真实类别 | 可识别的训练词 | 结果 |
| --- | --- | --- | --- |
| 自然语言处理技术 | 科技 | 技术 | 科技 |
| 垃圾分类环保措施 | 环境 | 无 | 拒判 |
| 充足睡眠大脑恢复 | 健康 | 无 | 拒判 |
| 课堂结合教育技术 | 教育 | 技术 | 科技 |

模型有表示的两句只剩同一个“技术”，因此必然得到同一预测。这就是篇首 $f(a)=f(b)$ 的完整实录。把两个分母写全，覆盖率为 $2/4$，已覆盖样本中的正确率为 $1/2$，整个留出集上成功给出正确类别的比例为 $1/4$。不要只挑一个最好看的比例。

要做下一轮实验，可以保持四条留出不变，用字符 n-gram 做对照，看能否保住“教育、课堂”等词的一部分。若“教育”本来就多次出现在训练表里，却被切成“在线教育”等完整词，先核查分词边界。随后用新的数据验收。实体分词、语料规模、表示模型最好每次只改一项。

> **第 05 章复做**　把词表命中率、前两名分数及分差打印到一起。为问答准备一个未知主题、一对否定句和一对角色互换句。逐条写下模型需要保留哪种信息，再选择修复词表、调整池化还是换编码器。

[回到运行约定](#setup) · [进入第 06 章](#ch06)

---

<a name="ch06"></a>

## 06　神经网络的前向、损失与反向传播

**[阅读讲义　神经网络的前向、损失与反向传播](lessons/06.md)**

把短评转换成向量后，接下来该怎样改变权重？为了把这件事讲清楚，先固定一个样本，手算一个参数怎么影响损失。再把同一条计算路径推广到批量、卷积和循环网络。最后比较三个观察量，前向的损失、反向的梯度和更新后的参数差。

<a name="activation"></a>

### 6.1　先算一个神经元，沿一条路径追到输入权重

感知器先做加权求和 $a=w^\top x+b$，再按阈值决定类别。它给出的边界是一个超平面。若两层之间没有非线性，$(xW_1+b_1)W_2+b_2=x(W_1W_2)+(b_1W_2+b_2)$，仍可合成一次仿射变换。隐藏层增加表达能力的关键之一，是在线性层之间加入非线性。

设单样本只有一个输入和一个隐藏单元。令 $x=2,w=0.5,b=0$，隐藏层用 ReLU，输出权重 $v=0.8$，输出偏置 $c=-0.8$。真实标签 $y=1$。

| 步骤 | 前向表达式 | 数值 |
| --- | --- | ---: |
| 输入层到隐藏层 | $a=wx+b$ | 1 |
| 非线性 | $h=\max(0,a)$ | 1 |
| 输出得分 | $z=vh+c$ | 0 |
| 正类概率 | $p=1/(1+\exp(-z))$ | 0.5 |
| 二元交叉熵 | $L=-y\log p-(1-y)\log(1-p)$ | 0.693147 |

从损失往回，$\partial L/\partial z=p-y=-0.5$。这一项乘局部导数，就能沿路径继续传递。

$$
\frac{\partial L}{\partial w}
=\underbrace{(p-y)}_{-0.5}\,
 \underbrace{v}_{0.8}\,
 \underbrace{\mathbf 1[a>0]}_1\,
 \underbrace{x}_2=-0.8.
$$

同时 $\partial L/\partial v=(p-y)h=-0.5$，$\partial L/\partial b=-0.4$，$\partial L/\partial c=-0.5$。为了看清一个参数的作用，暂时只更新 $w$。学习率取 0.1，则 $w'=0.5-0.1\times(-0.8)=0.58$。重新前向，$h'=1.16$，$z'=0.128$，$p'\approx0.5320$，损失约为 0.6312。负梯度意味着在当前位置适当增大这个权重能降低损失。

若把 $b$ 改成 −2，则 $a=-1$，ReLU 的局部导数为 0，来自这个样本的输入权重梯度也为 0。输出偏置仍可能收到梯度。调试时只检查最后一层有无梯度，可能错过前面某层一直学不动。

#### 把激活曲线和导数放在一起看

| 函数 | 输出 | 对输入的导数 | 对训练的影响 |
| --- | --- | --- | --- |
| Sigmoid | $\sigma(a)\in(0,1)$ | $\sigma(a)(1-\sigma(a))$ | 最大 0.25，两端饱和，适合输出独立二元概率 |
| Tanh | $h=\tanh(a)\in(-1,1)$ | $1-h^2$ | 零点斜率为 1，绝对值接近 1 时梯度小 |
| ReLU | $\max(0,a)$ | 正区间为 1，负区间为 0 | 正区间不压缩斜率，长期落在负区间的单元可能失活 |
| Leaky ReLU | $\max(\alpha a,a)$，$0<\alpha<1$ | 负区间为 $\alpha$ | 给负区间保留梯度路径 |

<a name="lab13"></a>

**实验 13　重画激活函数，同时画出它们传回的梯度因子。** ReLU 在零点不可导，示例在零点取 0。

```python
x = np.linspace(-6,6,601)
s = 1/(1+np.exp(-x))
t = np.tanh(x)
r = np.maximum(x,0)
fig, ax = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
for name, color, y, dy in [
    ("Sigmoid","#20736a",s,s*(1-s)), ("Tanh","#cf6633",t,1-t*t),
    ("ReLU","#3159a6",r,(x>0).astype(float))]:
    ax[0].plot(x,y,label=name,color=color,lw=2)
    ax[1].plot(x,dy,label=name,color=color,lw=2)
for a,title in zip(ax,["Activation","Derivative"]):
    a.set(xlabel="Input",title=title)
    a.axvline(0,color="gray",ls=":",lw=1)
    a.legend(frameon=False)
    a.grid(alpha=0.15)
print(s[300]*(1-s[300]), s[-1]*(1-s[-1]), 1-t[-1]**2)
plt.show()
```

![三种激活函数和局部导数，横轴为激活前的输入](images/activation.png)

*图 3　左图看输出范围，右图看梯度如何被缩放。ReLU 的零点是折角。*

当输入为 6 时，Sigmoid 的导数约为 0.00247，Tanh 的导数约为 0.0000246。若一条路径上连续十个 Sigmoid 的输入都为零，单看激活导数的乘积也只有 $0.25^{10}\approx9.54\times10^{-7}$。真实网络还会乘上各层权重矩阵，并汇合多条路径。这个数字用于理解局部衰减，不能直接当成实际模型梯度。

**Softmax 要另外看。** 它把一组类别得分变成总和为 1 的分布。对横轴上 601 个不同输入点只做一次 Softmax，会让所有横坐标相互竞争。若要画二分类概率随 $x$ 的变化，应对每个样本的两个 logits 例如 $[0,x]$ 单独归一化，此时第二类概率就是 Sigmoid。批量代码要沿类别轴操作。

<a name="xor"></a>

### 6.2　从单条链到两层网络，手写一个 XOR 分类器

XOR 的四个点中，$(0,0),(1,1)$ 为 0，$(0,1),(1,0)$ 为 1。若一条直线能将两类严格分开，两个正例得分之和应大于两个负例得分之和。可线性打分时，两边之和都恰好是 $w_1+w_2+2b$，矛盾。隐藏层可以先产生多个非线性特征，再让输出层组合它们。

用矩阵表示，设 $X$ 为 $B\times d$，隐藏宽度为 $H$，类别数为 $C$。下面用 $A$ 表示激活前的矩阵，$U$ 表示激活后的矩阵，代码中写为 `H`。

$$
A=XW+b,\qquad U=\tanh A,\qquad Z=UV+c,\qquad
P_{ik}=\frac{\exp Z_{ik}}{\sum_j\exp Z_{ij}}.
$$

单个样本令 $m_i=\max_k Z_{ik}$，计算 $\log P_{ik}=Z_{ik}-m_i-\log\sum_j\exp(Z_{ij}-m_i)$。同一行减去常数不改变比例，最大的指数被压到 1。对独热真值 $Y$ 取批均损失

$$
L=-\frac1B\sum_i\sum_k Y_{ik}\log P_{ik}.
$$

把一行损失写成 $\log\sum_j\exp z_j-\sum_j y_jz_j$，对第 $k$ 个得分求导，第一项得到 $p_k$，第二项得到 $-y_k$。因此反传从 $D_Z=(P-Y)/B$ 开始。由链式法则

$$
\begin{aligned}
\nabla_V L&=U^\top D_Z,&\nabla_c L&=\sum_i D_{Z,i},\\
D_A&=(D_ZV^\top)\odot(1-U^2),\\
\nabla_W L&=X^\top D_A,&\nabla_b L&=\sum_i D_{A,i}.
\end{aligned}
$$

$U^\top$ 是 $H\times B$，乘 $B\times C$ 得 $H\times C$，与输出权重 $V$ 同形。偏置在每个样本中共享，反向要把广播出去的贡献沿批次轴加回来。若梯度形状可以依赖广播凑巧执行，仍要核对是否等于参数形状。

<a name="lab14"></a>

**实验 14　NumPy 从零训练两层分类器。** 固定随机初始化，保存所有梯度，再统一更新四组参数。

```python
X = np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
Y = np.eye(2)[[0,1,1,0]]
rng = np.random.default_rng(42)
W = rng.normal(0, 0.6, (2,4))
V = rng.normal(0, 0.6, (4,2))
b, c = np.zeros(4), np.zeros(2)

def forward():
    H = np.tanh(X@W + b)
    Z = H@V + c
    Z -= Z.max(axis=1, keepdims=True)
    logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    return H, np.exp(logp), -(Y*logp).sum()/len(X)

for step in range(1001):
    H, P, loss = forward()
    if step in (0,1,100,1000):
        print(step, loss, P.argmax(axis=1))
    if step == 1000:
        break
    dz = (P-Y)/len(X)
    dh = (dz @ V.T)*(1-H**2)
    grads = [X.T@dh, dh.sum(0), H.T@dz, dz.sum(0)]
    for param, grad in zip([W,b,V,c],grads):
        param -= 0.3*grad
assert np.array_equal(P.argmax(1), Y.argmax(1))
```

| 已完成的更新次数 | 当前均值损失 | 按输入顺序的预测类别 |
| ---: | ---: | --- |
| 0 | 0.71379 | 0、1、0、1 |
| 1 | 0.70719 | 0、1、0、1 |
| 100 | 0.27771 | 0、1、1、0 |
| 1,000 | 0.00506 | 0、1、1、0 |

第一步损失下降但没有样本跨越决策边界。第 100 步已经全对，交叉熵仍有下降空间，因为真类的概率还可以继续提高。四个点都是训练数据，这个实验验证了表达能力与更新路径，不能证明网络对其他任务的泛化。

#### 一次更新究竟使用了哪些样本

- 全批量梯度下降每次使用整个训练集。单样本随机梯度每次取一条。小批量方法每次用一小组样本，在更新频率、计算效率和梯度波动之间取舍。训练 100 轮并不意味着只更新 100 次，需结合每轮批次数和是否累积梯度。
- 若损失写成批均值，梯度也应除以 $B$，且只除一次。把同一批复制一遍，均值损失与均值梯度应保持不变，总和梯度会翻倍。这个测试很适合排查“换批量大小后训练突然不稳定”。
- SGD 按当前梯度走一步，动量法累积过去的方向。Adam 维护梯度与梯度平方的指数滑动平均，经偏差修正后近似按 $\eta\hat m/(\sqrt{\hat v}+\epsilon)$ 调整参数。使用动量、自适应步长或权重衰减时，参数变化不再等于学习率乘当前梯度。实验 18 刻意选择普通 SGD 方便验算。

<a name="cnn"></a>

### 6.3　卷积和池化怎样保留局部顺序

词袋丢顺序，二元组可以恢复固定长度的局部搭配。卷积提供另一种做法，把同一组可学习权重滑过每个位置，寻找有用的局部模式。例如句子里“不”紧邻“喜欢”，两者顺序对结果有影响。文本卷积通常沿序列轴滑动，词向量维度作为输入通道。先在二维小表上看清楚一次计算。

输入边长 $n$，卷积核边长 $k$，步长 $s$，两侧各补 $p$ 个位置，膨胀率为 1，则该轴输出长度为

$$
n_{\rm out}=\left\lfloor\frac{n+2p-k}{s}\right\rfloor+1.
$$

深度学习库常用的卷积运算实际执行互相关，不预先翻转核。核 $K=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$ 作用于左上角 $\left(\begin{smallmatrix}1&2\\0&1\end{smallmatrix}\right)$ 时得到 $1-2+0+1=0$。右移一格得到 $2-0+0+2=4$。参数在各位置共享，反传时也会将各位置的贡献累加。

<a name="lab15"></a>

**实验 15　一张 4×4 输入，卷积后接 ReLU 和最大池化。** 输入维度依次是批次、通道、高、宽。池化步长也设置为 1，便于观察相邻窗口如何重叠。

```python
import torch
from torch.nn import functional as F

x = torch.tensor([[[[1.,2,0,0], [0,1,2,0], [1,0,1,2], [0,1,0,1]]]], requires_grad=True)
w = torch.tensor([[[[1.,-1.],[0.,1.]]]])
h = F.conv2d(x, w)
y = F.max_pool2d(F.relu(h), kernel_size=2, stride=1)
y.sum().backward()
print("卷积", h.detach()[0,0], "池化", y.detach()[0,0], "输入梯度", x.grad[0,0])
assert h.shape == (1,1,3,3) and y.shape == (1,1,2,2)
```

$$
\mathrm{Conv}(X)=
\begin{pmatrix}0&4&0\\-1&0&4\\2&-1&0\end{pmatrix},
\qquad
\mathrm{Pool}(\mathrm{ReLU}(\mathrm{Conv}(X)))=
\begin{pmatrix}4&4\\2&4\end{pmatrix}.
$$

将四个池化输出求和，反向时每个窗口的梯度先传到获胜位置。平均池化会把它分给各个参与位置。右上窗口恰好有两个 4，最大值的选择会影响具体梯度路径。用有限差分核对时应避开并列最大值和 ReLU 的折角。用于文本时，全局最大池化可以回答“某模式是否出现过”，却可能丢掉具体位置与次数。若句子带补齐，必须屏蔽包含无效位置的窗口，否则补齐区可能赢得最大值。

<a name="padding"></a>

### 6.4　短评作业，训练之前先把标签和时间轴对齐

[中文商品短评](data/reviews_zh.csv)是循环网络作业的数据，共 32 行，17 条正面、15 条负面。“质量差”出现两次，标签都为 0。若分到训练和测试两边，原句记忆就可能进入测试成绩。这里对同文同标签记录保留一次，先做分层拆分，再只从训练句子建词表。若同文异标签，应先检查标注或上下文，不能任意保留第一条。

原练习把未知词和补齐位置都写成 0，补齐到五步后取最后一个输出。需要分清两种情况。

| 位置 | 含义 | 本篇编码 | 应有行为 |
| --- | --- | --- | --- |
| 未登录词 | 原句确实有内容，但训练词表没见过 | `<UNK>=1` | 保留该位置，记录命中率 |
| 补齐 | 原句已经结束 | `<PAD>=0` | 不推进该样本的有效状态，损失也不应把此处当新词 |
| 已知词 | 训练词表中的正常输入 | 从 2 开始 | 训练和部署共用同一编号 |

<a name="lab16"></a>

**实验 16　重新构建序列，核对输入形状和留出词表覆盖。**

```python
d = read("reviews_zh")
print(len(d), d.positive.value_counts().to_dict(), d[d.duplicated("text", keep=False)])
assert d.groupby("text").positive.nunique().max() == 1
d = d.drop_duplicates("text").reset_index(drop=True)
tr, te = train_test_split(d.index.to_numpy(), test_size=0.25,
                          stratify=d.positive, random_state=42)
rows = [jieba.lcut(s) for s in d.text]
vocab = {"<PAD>":0, "<UNK>":1}
for w in sorted({w for i in tr for w in rows[i]}):
    vocab[w] = len(vocab)

def pack(row, width=5):
    ids = [vocab.get(w, 1) for w in row[:width]]
    return ids + [0]*(width-len(ids)), len(ids)

ids, length = zip(*(pack(r) for r in rows))
ids = np.array(ids)
print("词表",len(vocab),"未见词数",int((ids[te] == 1).sum()))
print("训练输入", np.eye(len(vocab))[ids[tr]].transpose(1,0,2).shape)
print(pd.DataFrame({"句子":d.text.iloc[te],"词ID":ids[te].tolist()}))
assert (ids != 0).sum() == sum(length)
```

去重后 31 句，23 句训练、8 句留出。训练词表含两个特殊编号，共 31 行。每句按分词顺序保留前 5 项。独热表经索引后原形状为 $(23,5,31)$，转置后为 $(5,23,31)$，依次对应时间、批次、词表。`transpose` 交换维度，直接 `reshape(5,23,31)` 会改变不同样本与时间步的对应关系。

留出集出现 7 个未知词位置。本次“发货快”变成 `[1,18,0,0,0]`，“发货太慢”变成 `[1,11,0,0,0]`，“价格合理”整句只剩 `[1,0,0,0,0]`。若将最后一种输入预测为正面并碰巧正确，不能据此声称模型学会了“合理”。此外，严格从训练集建词表时，训练词都在表内，`<UNK>` 这一行可能从未收到任务梯度。可以单独统计未见词，研究以一定概率把训练词替换成未知符号，或改用字符表示，再在验证集比较。

还有两个维度问题会影响结论。把 `<PAD>` 送入普通独热编码会在第 0 列写入 1，完全可能参与训练。即使令补齐词向量全为零，循环更新仍有 $h_{t-1}R+b$，状态依然可能改变。要显式保留旧状态、读取各自最后有效步，或采用打包序列。真实句子若超过五个词，截断还可能删掉“但是质量差”这样的结尾。应先统计截断率，并按原始长度分组看错误。

<a name="bptt"></a>

### 6.5　手写循环网络，逐步检查反向传播

学员练习把任务拆成预处理、前向和损失计算，并提示还未实现参数更新。这正好可以把训练分成三个测试。先验证同一输入和同一参数的前向是否稳定，再验证梯度是否正确，最后验证更新后的参数和损失。

只看**整句一个类别、只在结尾计算一次损失**的模型。每一步共享输入权重 $W$、循环权重 $R$、偏置 $b$。$m_t$ 是形状为 $B\times1$ 的有效位置掩码，有效为 1，补齐为 0。采用行向量约定

$$
\begin{aligned}
a_t&=X_tW+h_{t-1}R+b,\qquad \tilde h_t=\tanh a_t,\\
h_t&=m_t\odot\tilde h_t+(1-m_t)\odot h_{t-1},\qquad h_0=0,\\
Z&=h_TV+c,\qquad P=\mathrm{softmax}(Z).
\end{aligned}
$$

公共准备中的 `tiny_batch` 用三行时间步表示两条序列。第一条为 $[1,2,1]$，第二条为 $[2,1,\mathrm{PAD}]$。两种有效符号分别映射为 $(1,0)$ 和 $(0,1)$。两条序列共享矩阵，最后一步第二条必须把旧状态原样传下去。

| 缓存或参数 | 形状 | 反向时为什么需要 |
| --- | --- | --- |
| $X_t$ | $B\times d$ | 累加输入权重梯度 |
| $h_0,\ldots,h_T$ | 每项 $B\times H$ | 计算 Tanh 的导数、循环权重梯度和读出层梯度 |
| $W,R,V$ | $d\times H,\ H\times H,\ H\times C$ | 梯度透过原权重传向更早位置 |
| $P,Y$ | $B\times C$ | 从最后的分类损失得到 $D_Z$ |
| $m_t$ | $B\times1$ | 把有效更新和直接复制状态的梯度分开 |

#### 为什么最后一步有损失，第一步仍有梯度

设 $G_t=\partial L/\partial h_t$，首先得到

$$
D_Z=(P-Y)/B,\qquad
\nabla_V L=h_T^\top D_Z,\qquad
\nabla_c L=\sum_i D_{Z,i},\qquad
G_T=D_ZV^\top.
$$

随后从 $T$ 倒数到 1。先通过激活，再回到前一个状态。

$$
D_t=m_t\odot G_t\odot(1-\tilde h_t^2),\qquad
G_{t-1}=D_tR^\top+(1-m_t)\odot G_t.
$$

在有效位置 $h_t=\tilde h_t$，可以使用缓存的 $h_t$。补齐位置则 $D_t=0$，$G_{t-1}=G_t$。如果只将补齐处梯度清零，忘记第二项，最后一个填充位置反而会截断整句的反向路径。

$$
\nabla_W L=\sum_t X_t^\top D_t,\qquad
\nabla_R L=\sum_t h_{t-1}^\top D_t,\qquad
\nabla_b L=\sum_t\sum_i D_{t,i}.
$$

同一个 $R$ 在多个位置出现，所以梯度是求和。整句分类只在最后读出一次，前面的时间步通过 $G_t$ 间接收到梯度。若任务换成逐字符预测下一字符，每个有效时间步都有自己的输出损失，反传时还要把当步输出传来的梯度加进去。混用两种目标是常见的代码迁移错误。

#### 找出一个能运行、损失也可能下降的导数错误

如果函数 `tanh_derivative(a)` 接收激活前的值，返回 `1 - np.tanh(a)**2` 是对的。教师示例调用时传入了已经激活的隐藏状态 `h`，于是实际算了 $1-\tanh^2(h)$。以 $a=2$ 为例，$h\approx0.9640$，正确导数约 0.0707，重复一次 Tanh 后得到约 0.44。信号本该衰减，却被人为放大。另一个问题是前向损失按批求平均时，反向起点也应除以 $B$。本次只切换重复 Tanh 这一处，其他条件保持一致。

如何独立得出哪个实现对？只改变一个参数元素 $\theta_j$，用中心差分近似其偏导。

$$
g_j^{\rm num}=\frac{L(\theta+\epsilon e_j)-L(\theta-\epsilon e_j)}{2\epsilon}.
$$

固定输入和参数，关闭随机扰动，用双精度计算。每测一个元素都恢复原值。$\epsilon$ 太大会引入截断误差，太小又会因两个接近的浮点数相减丢精度。先用 $10^{-5}$ 检查平滑的小网络。梯度裁剪和优化器都要放在核对之后。

<a name="lab17"></a>

**实验 17　对全部 16 个标量参数执行数值检查。** 五组参数依次包含 4、4、2、4、2 个数。代码中 `H[0]` 是初态，因此 Python 第 `t` 次循环的输出缓存为 `H[t+1]`。

```python
X, mask, Y, params = tiny_batch()
W, R, b, V, c = params

def forward():
    H = [np.zeros((len(Y), W.shape[1]))]
    for x, m in zip(X, mask):
        h = np.tanh(x@W + H[-1]@R + b)
        H.append(np.where(m, h, H[-1]))
    z = H[-1]@V + c
    logp = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
    return -(Y*logp).sum()/len(Y), H, np.exp(logp)

def backward(double_tanh=False):
    loss, H, P = forward()
    dz = (P-Y)/len(Y)
    dW, dR, db = [np.zeros_like(a) for a in (W,R,b)]
    dh = dz @ V.T
    for t in reversed(range(len(X))):
        h = np.tanh(H[t+1]) if double_tanh else H[t+1]
        da = mask[t]*dh*(1-h*h)
        dW += X[t].T @ da
        dR += H[t].T @ da
        db += da.sum(0)
        dh = da @ R.T + (~mask[t])*dh
    return [dW, dR, db, H[-1].T @ dz, dz.sum(0)]

def numeric(a, eps=1e-5):
    g = np.zeros_like(a)
    for ix in np.ndindex(a.shape):
        old = a[ix]
        a[ix] = old + eps
        hi = forward()[0]
        a[ix] = old - eps
        lo = forward()[0]
        a[ix] = old
        g[ix] = (hi-lo)/(2*eps)
    return g

num = [numeric(a) for a in params]
for wrong in [True,False]:
    g = backward(wrong)
    error = max(np.max(abs(x-y)) for x,y in zip(num,g))
    print("重复 tanh", wrong, "最大绝对差", error, "dW[0,0]", g[0][0,0])
assert error < 1e-8
print(forward()[0], np.linalg.norm(np.concatenate([x.ravel() for x in g])))
```

| 反向公式 | 第一项输入权重的梯度 | 全参数最大绝对差 |
| --- | ---: | ---: |
| 对隐藏状态再算一次 Tanh | 0.04099594 | 约 0.005246 |
| 直接使用缓存，导数取 $1-h^2$ | 0.04059750 | 约 $1.06\times10^{-11}$ |

两种写法的第一项梯度连符号都相同，训练一小步可能都使损失下降。因此除了看训练曲线，至少保留一个极小、可重复的梯度检查样例。这里用了绝对误差，参数尺度差别较大时也可报告 $\lvert g_{\rm num}-g\rvert/\max(10^{-8},\lvert g_{\rm num}\rvert+\lvert g\rvert)$。接近零的梯度应同时看绝对误差，避免相对误差被放大。

<a name="torch"></a>

### 6.6　换成 PyTorch，同一输入、同一参数、同一损失

循环反传中，梯度沿时间多次乘以循环矩阵和激活的局部导数。若某些方向反复放大，就可能出现梯度爆炸。梯度裁剪限制当前更新前的梯度规模，对已经衰减到接近零的方向没有恢复作用。

课堂手写版本使用 `np.clip(g,-5,5)`，每个分量分别截断。另一种方案把所有参数梯度拼成一个长向量 $g$，规定最大范数 $\tau$。

$$
g'=g\min\left(1,\frac{\tau}{\lVert g\rVert_2+\epsilon}\right).
$$

举例，原梯度为 $(6,8)$，阈值为 5。逐元素截断得到 $(5,5)$，总范数仍大于 5，方向也变了。按总范数缩放约得 $(3,4)$，长度为 5，方向不变。两种方案的阈值不能直接比较。

<a name="lab18"></a>

**实验 18　以实验 17 的同一批数据核对自动求导，再实际更新一次。** 此处将裁剪阈值刻意设为 0.05，让缩放效果可见。`cross_entropy` 直接接收得分以及整数类别标签，内部完成稳定的对数归一化。不要先做一次 Softmax 再把概率当成得分。

```python
import torch
from torch.nn import functional as F

X, mask, Y, values = tiny_batch()
x, m = torch.from_numpy(X), torch.from_numpy(mask)
target = torch.tensor(Y.argmax(1), dtype=torch.long)
params = [torch.nn.Parameter(torch.from_numpy(a.copy())) for a in values]
W, R, b, V, c = params
opt = torch.optim.SGD(params, lr=0.1)

def loss_fn():
    h = x.new_zeros((len(target), 2))
    for xt, mt in zip(x,m):
        h = torch.where(mt, torch.tanh(xt@W+h@R+b), h)
    return F.cross_entropy(h@V+c, target)

def flat():
    return torch.cat([p.detach().flatten() for p in params])

before = flat()
print("前向两次", loss_fn().item(), loss_fn().item())
assert torch.equal(before, flat())
opt.zero_grad(set_to_none=True)
loss = loss_fn()
loss.backward()
assert torch.equal(before, flat())
print("dW[0,0]", W.grad[0,0].item())
norm = torch.nn.utils.clip_grad_norm_(params, max_norm=0.05)
print("裁剪前", norm.item(), "裁剪后",
      torch.cat([p.grad.flatten() for p in params]).norm().item())
opt.step()
print("参数差", (flat()-before).norm().item(), "更新后损失", loss_fn().item())
assert (flat()-before).norm().item() > 0
```

| 停下来的位置 | 本次观测 | 能证明什么 |
| --- | --- | --- |
| 仅重复前向 | 两次损失都为 0.72730176 | 计算损失本身没有改写这组参数 |
| `loss.backward()` 后 | `W.grad[0,0]` 约 0.04059750，参数差仍为 0 | 手写与自动求导的这项梯度一致 |
| 总范数裁剪后 | 0.17265687 降到约 0.050000 | 裁剪发生在更新之前，函数返回的是裁剪前的范数 |
| `opt.step()` 后 | 参数差约 0.005，重新计算损失为 0.72644453 | 普通 SGD 下，参数差与 $0.1\times0.05$ 相符 |

`zero_grad` 清除上一轮残留的参数梯度，`backward` 对当前计算图求导并累加到梯度缓冲区，`step` 根据这些梯度和优化器状态更新权重。故意做梯度累积时可跨多个小批次再更新，注意按实际样本数缩放损失。若只训练单批却一直没有清梯度，后一次梯度会混入旧结果。

还要注意保存参数快照的方式。只做 `old = W` 让新旧名字指向同一对象，更新后两边同时改变。只调用 `detach()` 也可能共享存储。可使用 `W.detach().clone()`，本例用 `torch.cat` 建新张量。更新前存下的 `loss.item()` 仍代表旧权重下那次前向结果，比较更新后损失要再运行一次前向。


<a name="generalize"></a>

### 6.7　回到短评，训练全对之后还剩哪些错误

最后把连接起来的各步放回真实作业规模。样本和实验 16 用同一套去重、拆分和词表规则。输入从独热向量改成整数查表，八维词向量和分类网络一起训练。使用 `pack_padded_sequence` 按真实长度跳过补齐位置，读取单层单向 RNN 的最后有效状态。用训练集更新 100 次，最后才看一次留出结果。

<a name="lab19"></a>

**实验 19　记录训练损失、裁剪前梯度和留出错例。** 无需 GPU 或外部模型。调用 `net.eval()` 切换模型行为，`torch.no_grad()` 关闭评估时的梯度记录。两者用途不同。

```python
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

d = read("reviews_zh").drop_duplicates("text").reset_index(drop=True)
tr, te = train_test_split(np.arange(len(d)), test_size=0.25, random_state=42, stratify=d.positive)
rows = [jieba.lcut(s)[:5] for s in d.text]
vocab = {w:i+2 for i,w in enumerate(sorted({w for i in tr for w in rows[i]}))}
ids = [torch.tensor([vocab.get(w,1) for w in r], dtype=torch.long) for r in rows]
lengths = torch.tensor([len(r) for r in ids])
assert lengths.min() > 0
X = pad_sequence(ids, batch_first=True, padding_value=0)
y = torch.tensor(d.positive.to_numpy(), dtype=torch.long)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab)+2, 8, padding_idx=0)
        self.rnn = nn.RNN(8,16,batch_first=True)
        self.out = nn.Linear(16,2)

    def forward(self, idx):
        z = self.emb(X[idx])
        packed = pack_padded_sequence(z, lengths[idx], batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        return self.out(h[-1])

torch.manual_seed(42)
net = Net()
opt = torch.optim.Adam(net.parameters(), lr=0.025)
criterion = nn.CrossEntropyLoss()
history = []
net.train()
for step in range(100):
    opt.zero_grad(set_to_none=True)
    loss = criterion(net(tr),y[tr])
    loss.backward()
    gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    history.append((loss.item(),gn.item()))

net.eval()
with torch.no_grad():
    print("训练答对", int((net(tr).argmax(1)==y[tr]).sum()), "/", len(tr))
    pred = net(te).argmax(1).numpy()
print(history[0],history[-1])
print(confusion_matrix(y[te].numpy(), pred, labels=[0,1]))
print(pd.DataFrame({"句子":d.text.iloc[te],"真实":y[te].numpy(),"预测":pred}))
fig, ax = plt.subplots(figsize=(8,3.6),layout="constrained")
ax.plot(history,label=None)
ax.set(title="RNN training on 23 short reviews", xlabel="Step", yscale="log")
ax.legend(["Mean cross-entropy","Gradient norm before clipping"])
ax.grid(alpha=0.2)
plt.show()
```

![23 条短评的训练损失和裁剪前梯度总范数，纵轴为对数尺度](images/rnn.png)

*图 4　蓝线为批均交叉熵，橙线为裁剪前总梯度范数。两条线只来自训练样本。横轴第 0 点对应第一次更新前，最后一点对应第 100 次更新前。*

本次记录的损失从约 0.7473 降到 0.000018。训练集 23 条全部答对，留出集只答对 5/8。以正面为正类，混淆矩阵如下。

| 真实标签 | 预测负面 | 预测正面 |
| --- | ---: | ---: |
| 负面 | 2 | 2 |
| 正面 | 1 | 3 |

准确率为 62.5%，正类精确率为 $3/5=60\%$，召回率为 $3/4=75\%$。每错一条，准确率就变动 12.5 个百分点。更有价值的是把三条错误记录和一条猜对的记录接回词表。

| 短评 | 实际 / 预测 | 诊断线索 |
| --- | --- | --- |
| 包装破损 | 负 / 正 | “包装”保留，“破损”成为未知词。训练里有“包装好”“包装精美” |
| 性价比高 | 正 / 负 | “高”未知，训练里同前缀的“性价比低”为负面 |
| 价格高 | 负 / 正 | 同一个“高”在这里意味着负面。仅提高单词覆盖率仍需学习搭配 |
| 价格合理 | 正 / 正 | 全句被切成一个词，又映射为未知编号。输出正确不代表读懂了内容 |

这些是可核对的线索，不能直接认定为唯一原因。下一步可固定训练集，构造“包装好 / 包装破损”“性价比高 / 价格高”这两组反例。比较词级、字符级和字符 n-gram，检查错误先发生在切词、编号还是上下文组合。为避免针对这 8 条反复调参，正式验证时还需独立的新评论。

本篇在这里停下，只解决如何把最后一步损失正确传回共享参数。序列变长时，较早位置对最后输出的影响可能越来越弱。下一篇再从这个问题进入 RNN、LSTM、GRU 的状态传递与门控。

---

<a name="review"></a>

## 复做与验收

<a name="diagnosis"></a>

### 沿着第一个异常定位问题

| 看到的现象 | 先核对什么 | 可复做的实验 |
| --- | --- | --- |
| 正反两句话分数完全相同 | 先打印切词，再比较保留的列、词表覆盖和顺序是否参与编码 | [01](#tokens)、[11](#faq) |
| 邮件换了内容，概率始终相同 | 检查特征行非零数，再与训练先验比较 | [03](#mail) |
| 无关查询总能查到第一条答案 | 检查零向量、并列排序、返回条数与拒答条件 | [05](#search)、[11](#faq) |
| 所有词对余弦都很高 | 增加困难负例，切换种子和降采样，核查词对排序 | [07](#word2vec) |
| 仅聚类表现看起来不错 | 把交叉表、覆盖率、语料边界和独立分类结果并列 | [12](#topics) |
| 训练损失不动 | 检查是否重复打印同一前向结果，核对梯度、优化器参数组和参数快照 | [17](#bptt)、[18](#torch) |
| 增加末尾补齐后输出变了 | 查最后有效位置、掩码和隐藏状态复制路径 | [16](#padding)、[17](#bptt) |
| 训练样本全对，新样本仍常错 | 复核重复文本、未登录词、类别分布和真正的留出错例 | [19](#generalize) |

<a name="questions"></a>

### 六道自测

建议先隐藏右栏，至少写出一次手算、一个断言或一个反例，再对照答案。

| 问题 | 核对思路 |
| --- | --- |
| 1．把第一句中的“今天”再写三遍，IDF 会变吗？ | 不变，出现过它的文档仍为 3 篇。TF 改变，整行归一化后其他词的分量也会改变 |
| 2．对同一非空查询，把每个词都重复一遍会改变检索排序吗？ | 实验 05 的线性词频与余弦下不会。若启用对数词频、二元词组或长度惩罚则要重新推导 |
| 3．FastText 能为随机拼写给出 32 维向量，能认定训练见过它吗？ | 查整词词表。词表命中、子词合成和语义正确是三项不同检查 |
| 4．句子换序后，使用 IDF 加权的静态词向量能自动区分主客体吗？ | 同一组词及其计数不变时，加权和仍然相同。需要真正依赖次序的特征 |
| 5．把实验 17 的第二条序列再补两个 PAD，最后状态和该样本的梯度应怎样变？ | 掩码为假时前向复制旧状态、反向原样传递梯度，结果应保持不变。若变化，先查补齐路径 |
| 6．把同一批输入复制一遍，均值交叉熵没变，梯度却恰好翻倍，先查哪里？ | 检查输出得分的梯度是否漏除以当前批量大小。再排查上一轮梯度是否未清除 |

### 一次完整复盘应留下的证据

1. **文本与标签**　数据规模、去重规则、切分单位、原句和词序。留一个含否定词的例子和一个全未知输入。
2. **表示与评估**　记录词表从哪里拟合、词表大小、覆盖率、零向量率、相似度计算方式和拒答条件。分类报告分子分母，检索保留候选和分数。
3. **训练与更新**　记录形状、损失归约、输入权重的一项梯度、最大差分误差、裁剪前后范数及一次参数变化。分开报告训练、验证、测试。
4. **失败案例**　至少保留一条“答对了却没有文本证据”和一条“分数很高却答错”的记录。说明怎样设计下一次实验来验证原因。

[回到实验导航](#labs) · [返回课程目录](../README.md) · [下一篇　序列建模、注意力与预训练语言模型](../part-03/README.md)
