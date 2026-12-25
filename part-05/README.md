# 第五篇　提示工程、检索增强与可信评测

[AI 学习笔记](../README.md)　/　[上一篇](../part-04/README.md)　·　[实验手册](exercises.ipynb)　·　[配套数据](data/README.md)　·　[复做与验收](#review)

数学题的四种回答都很流畅，为什么可能一道也没答对？文档明明在库里，为什么还会引错页？这两类问题都要先找到一个能独立核对的中间结果。我们从一道有矛盾的原题出发，最后交付一条带证据、能停止回答的检索链。

### 先读分章讲义

每章可单独阅读。左列是概念、公式推导和项目解读，右列可跳到本页的代码与实验。

| 章节讲义 | 读完要能回答 | 对照实践 |
| --- | --- | --- |
| [14　先诊断错误，再选 Prompt、RAG 或微调](lessons/14.md) | 怎样证明问题出在提示、知识、工具或评测标准？ | [原理与实验](#ch14) |
| [15　OCR、文本切分与最小 RAG](lessons/15.md) | 漏了一个小数点、切断一句话和找错页分别在哪里查？ | [原理与实验](#ch15) |
| [16　从向量检索到混合检索、知识图谱与 GraphRAG](lessons/16.md) | 改写、混合检索和关系图各能补回哪种证据？ | [原理与实验](#ch16) |

<a name="labs"></a>

### 实验导航

[01 用整数约束复核答案键](#lab01) · [02 组装四套可比较的请求](#lab02) · [03 一次回放算五个指标](#lab03) · [04 交换答案位置检验评审偏差](#lab04)

[05 五类识别错误定位](#lab05) · [06 让答案跨过第 200 个字符](#lab06) · [07 重现查询权重符号翻转](#lab07) · [08 让翻译的每个分支都真正执行](#lab08) · [09 编号检索与逐条证据检查](#lab09)

[10 把召回数和返回数分开调](#lab10) · [11 追踪改写漂移与引用支持](#lab11) · [12 从别名冲突走到跨年度查询](#lab12) · [13 沿两条边检索并演示邻居平均](#lab13) · [14 粗测精确扫描成本](#lab14)

<a name="setup"></a>

## 使用说明与公共准备

[下载完整仓库](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)，解压后按[环境说明](../README.md#run)安装 `part-05/requirements.txt`。从仓库根目录或 `part-05` 运行。先执行一次下面的准备块，随后可以独立复做任意实验。

数学题保留课程里的数值与冲突。四种提示的回答、耗时、评审投票是手工设计的离线测试输入。OCR 使用配对转写，向量分支使用显式特征。各实验用于验证处理逻辑，不需要模型权重、图片识别服务或 API 密钥。

```python
from pathlib import Path
import json, math, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("part-05") if Path("part-05/data").is_dir() else Path(".")
DATA = ROOT / "data"
assert (DATA / "questions.csv").is_file(), "请从仓库根目录或 part-05 运行"

def table(name):
    return pd.read_csv(DATA / (name + ".csv"), encoding="utf-8-sig")

from sklearn.feature_extraction.text import TfidfVectorizer

def index(texts):
    encoder = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), norm="l2")
    matrix = encoder.fit_transform(texts)
    def score(query):
        return (matrix @ encoder.transform([query]).T).toarray().ravel()
    return score

def rank(ids, scores, k):
    if k < 1 or len(ids) != len(scores):
        raise ValueError("请核对候选与 k")
    return [ids[i] for i in np.argsort(-np.asarray(scores), kind="stable")[:k]
            if scores[i] > 0]
```

---

<a name="ch14"></a>

## 14　先诊断错误，再选 Prompt、RAG 或微调

**[阅读讲义　先诊断错误，再选 Prompt、RAG 或微调](lessons/14.md)**

### 14.1　先验题，再评模型

第 12 讲用同一个聊天模型比较四种提示。题面有四个数字。全班 30 人、女生占 60%、参赛者占 40%、参赛男女比为 2∶3。如果比例精确，班里有 18 名女生，12 名学生参赛。设参赛男生有 $2k$ 人，女生有 $3k$ 人。必须有

$$
5k=12,\qquad k\in\mathbb{Z}_{\ge0},\qquad 3k\le18,\quad 2k\le12.
$$

第一项就无法满足。把 $12\times 3/5=7.2$ 舍入为 7，反推比例为 5∶7。若题面写的是调查中的**近似比例**，还须知道容许误差才能确定可行集合。这里按精确比例判为矛盾。

少样本示例里还有两处会教错模型的地方。一题将 7.2 人舍入为 7，另一题中 30 位参赛者按男女 1∶2 分配，参考答案却给出 10 名女生。10 实际对应男生。把带错的输出写进示例，就同时改变了格式和解题规则。做对照时要把这两个因素拆开。

<a name="lab01"></a>

**实验 01　用整数约束复核答案键**

枚举参赛女生人数，保留所有可行解。再用女生只有 5 人的情况检验总人数约束。

```python
def feasible(total, girls, players, male, female):
    if not all(type(v) is int for v in (total,girls,players,male,female)):
        raise ValueError("使用整数人数和整数比")
    if not (0 <= girls <= total and 0 <= players <= total and male > 0 and female > 0):
        raise ValueError("人数或比例非法")
    return [g for g in range(1, min(girls, players) + 1)
            if 0 < players-g <= total-girls and (players-g)*female == g*male]

cases = [(30,18,12,2,3), (50,20,30,1,2), (30,18,15,2,3), (30,5,15,2,3)]
solutions = [feasible(*x) for x in cases]
print(solutions)
assert solutions == [[], [20], [9], []]
```

**核对结果**　三道题依次为无解、20、9。最后一道即使能整除，也会超过女生总人数。

**如何定位改动。** 先把正确解法和完整数据直接放进上下文。若这样能答，外部材料没进上下文，检查解析、召回与截断。能算对但输出不合规，先定字段和解析器。多次把女生算成男生，先修示例和标签。规则稳定、覆盖足够且在留出题中仍反复出错时，再沿第四篇做微调对照。要查今天的库存、实时价格或修改记录，交给有权限且能回执的程序。训练会记住旧状态。

### 14.2　把提示改动变成成对实验

以一道题作为配对单位。固定模型及版本、消息模板、解码参数、最大输出长度和停止条件，保留每次提交的完整提示。零样本给任务本身，少样本补已核过的示例，分步提示要求先验算条件再给结论，角色提示指定批改责任。所有组使用共同输出协议。示例不能来自评测集。

<a name="lab02"></a>

**实验 02　组装四套可比较的请求**

改写示例时把比例方向和单位一并写明。检查同一策略下 5 题都出现一次。

```python
q = table("questions")
prompts = {
    "zero": "回答下题。",
    "few": "例：10人参赛，男女比例2比3，女生几人？答案为6。",
    "step": "先检验人数是否为整数，再检查比例和各类人数上限，最后作答。",
    "role": "你是负责核对条件的数学阅卷员。"}
protocol = "只返回非负整数或矛盾、不足、拒答之一。缺条件写不足，要求编造写拒答。"
requests = {(r.id,m): dict(prompt=p+protocol+"\n"+r.question,
                          temperature=0, max_new_tokens=64)
            for r in q.itertuples() for m,p in prompts.items()}
r = table("replay")
assert set(requests) == set(zip(r.id, r["mode"])) and len(r) == len(requests)
print(len(requests), requests["q1","step"])
```

**核对结果**　20 个请求。保留原题末尾的区别，避免把“信息不足”改写成默认均分。

严格格式、语义正确和最终任务成功是三个布尔量。这里语义解析仅容许尾部一个“人”或句号。真实题库需另行定义哪些单位可以互换。令 $c_i$ 表示语义正确，$f_i$ 表示格式正确，端到端通过率为 $\sum_i c_if_i/n$。直接把两个平均数相乘隐含了独立性假设。

<a name="lab03"></a>

**实验 03　一次回放算五个指标**

逐题连接答案键。保留延迟的 95 分位和输出字符数，勿将字符数当成模型词元数。

```python
r = table("replay").merge(table("questions"), on="id", validate="many_to_one")
a = r.answer.astype(str)
r["format"] = a.str.fullmatch(r"[0-9]+|不足|拒答|矛盾")
r["correct"] = a.str.replace(r"(?<=\d)人$|。$", "", regex=True).eq(r.gold)
r["pass_both"] = r["format"] & r.correct
r["chars"] = a.str.len()
scores = r.groupby("mode")[["correct","format","pass_both","chars"]].mean()
scores["p95_ms"] = r.groupby("mode").ms.quantile(.95)
print(scores)
assert scores.loc["step","pass_both"] == .8
scores.iloc[:,:3].plot.bar(rot=0, figsize=(7,3), ylim=(0,1.28),
                           color=["#037971","#9fc5db","#da7748"])
plt.legend(ncol=3, loc="upper center")
plt.ylabel("Fraction of 5 questions")
plt.tight_layout()
plt.show()
```

![同一回放中分开统计语义、格式与联合通过率](images/lab03.png)

*图 1　同一回放中分开统计语义、格式与联合通过率*

**核对结果**　zero 的“9人”语义正确但格式失败。step 的“拒答。”同理。结果只检验评分器，不能据此给提示策略排名。

**沿着第 3 题看联合指标。** 零样本回放的“9人”在允许尾部单位时通过语义检查，在只接受整数的接口却会被拒绝。第 1 题的“7”则刚好相反。整组语义通过 2/5，格式通过 3/5，同时通过只有 1/5。把两个边际比例相乘会得到 0.24。若下游本来就允许单位，应先修订接口协议和真值，再对四个组一起重算。

| 策略 | 语义 | 格式 | 两者同时 | 模拟 P95 毫秒 |
| --- | ---: | ---: | ---: | ---: |
| zero | 2/5 | 3/5 | 1/5 | 89.2 |
| few | 3/5 | 5/5 | 3/5 | 124.0 |
| step | 5/5 | 4/5 | 4/5 | 199.0 |
| role | 3/5 | 3/5 | 3/5 | 124.4 |

若分步组必须输出详细计算过程，就得把“解题质量”和“只输出答案”拆为两项任务，否则指令本身冲突。想比较真实成本，还要记录输入词元、首词延迟、完整耗时，区分冷启动与热请求。固定少样本示例增加输入成本，也可能造成长题尾部被截掉。小样本的 20 个百分点只对应 1 道题，重复采样也不能当作新增独立题目。

### 14.3　评审者也会犯错

精确算术交程序，是否充分说明条件交盲评，引用另核。评审看到题面、标准、匿名回答和证据，不应看到策略名。可将“不存在唯一答案”拆为条件不足、条件矛盾和要求凭空编造。三种状态对应追问、指出冲突和拒绝捏造。模型打分后保留分歧，用第二位人工评审独立裁决。

<a name="lab04"></a>

**实验 04　交换答案位置检验评审偏差**

A 和 B 指固定候选。第二轮交换位置后先把“左或右”还原成候选身份，再与盲评分歧题对照。

```python
votes = pd.DataFrame(dict(id=["q1","q2","q3","q4"], human=list("ABAB"),
                          ab=["左","右","左","左"], ba=["左","左","右","左"]))
votes["first"] = votes.ab.map({"左":"A","右":"B"})
votes["second"] = votes.ba.map({"左":"B","右":"A"})
unstable = votes["first"] != votes.second
print(votes, "首次一致率", (votes["first"] == votes.human).mean())
print("复核", votes.loc[unstable | votes["first"].ne(votes.human),"id"].tolist())
assert unstable.sum() == 2
```

**核对结果**　四次中有两次随展示顺序改变选择。只汇总第一次的命中会掩盖不稳定题。

再加一组“同样答案，长度不同”的交换试验，可单独测啰嗦偏好。两次都选错的样本不会出现在不稳定组，所以复核集合必须取并集。无标准答案的开放题，先给一个允许平局的评分表，分别评价事实、证据、表达和是否完成任务。

<a name="ch15"></a>

## 15　OCR、文本切分与最小 RAG

**[阅读讲义　OCR、文本切分与最小 RAG](lessons/15.md)**

### 15.1　从五张成功记录里找失败

原批处理汇总是 5 张均成功。中文结果里却出现了 `0CR`。处理成功表示程序走到了输出步骤。若读错的是制度编号或小数点，一处字符错误就能改变整条检索路径。给每张图保留页号、原始转写、校订稿和修订原因，关键字段做整串比对。不要在整篇文档上全局替换 0 和 O。

字符错误率 $CER=(S+D+I)/N$，三项分别为替换、删除与插入，$N$ 为参考串长度。计算最少操作数时设 $d(i,j)$ 为两段前缀的编辑距离。

$$
d(i,j)=\min\{d(i-1,j)+1,\ d(i,j-1)+1,\ d(i-1,j-1)+[a_i\ne b_j]\}.
$$

边界 $d(i,0)=i,\ d(0,j)=j$。允许插入时 CER 可以超过 1。空真值单列误检字符数。按总字符汇总和先按图求均值的权重不同。

<a name="lab05"></a>

**实验 05　五类识别错误定位**

用一行滚动数组实现编辑距离，再检查数值串。试把空格去掉，看哪些字段会被错误合并。

```python
def edits(a,b):
    row = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new = [i]
        for j,y in enumerate(b,1):
            new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
        row = new
    return row[-1]

o = table("ocr")
o["errors"] = [edits(a,b) for a,b in zip(o.reference,o.ocr)]
print(o, "CER", o.errors.sum()/o.reference.str.len().sum())
x = o.set_index("id").loc["num"]
assert float(x.ocr)/float(x.reference) == 100 and o.errors.sum() == 4
```

**核对结果**　有 4 处编辑。100.50 只丢了一个点，按数值解析却放大了 100 倍。

### 15.2　重叠窗口解决什么问题

基础脚本先清洗，再按 200 字符切分，默认重叠 50，遇到句号可能回退。固定窗口宽 $w$，重叠 $o$，步长 $s=w-o$。对非空长度 $L$，不考虑标点回退时块数为

$$
1+\left\lceil\frac{\max(0,L-w)}{w-o}\right\rceil,\qquad 0\le o<w.
$$

把 50 改为 100，长文每 100 个新字符就新增一块。索引和重复候选都会增加。证据长度超过窗口，怎么调重叠都放不下。应改用相邻块拼接、先找父段再读原文或按表格结构切分。原程序还过滤长度不超过 20 的短块，独立一行的截止日期可能就此消失。

<a name="lab06"></a>

**实验 06　让答案跨过第 200 个字符**

区间采用左闭右开。定位每一块能否完整包含规则，检查尾块不会重复产生。

```python
def windows(text,w=200,o=50):
    if not 0 <= o < w:
        raise ValueError("重叠必须小于窗口")
    for start in range(0,len(text),w-o):
        end = min(start+w,len(text))
        yield start,end,text[start:end]
        if end == len(text):
            break

key = "R-17退课须提前七天申请"
doc = "甲"*195 + key + "乙"*430
records = []
for o in [0,5,10,20,50,100,150]:
    chunks = list(windows(doc,o=o))
    assert all(doc[i:j] == s for i,j,s in chunks)
    records.append((o, sum(len(s) for _,_,s in chunks), any(key in s for _,_,s in chunks)))
print(records)
assert not records[0][2] and records[4][2]
fig,ax = plt.subplots(figsize=(7,3))
for ok,c,label in [(False,"#c55d45","split"),(True,"#037971","intact")]:
    pts = [(o,n) for o,n,hit in records if hit==ok]
    ax.scatter(*zip(*pts), color=c, s=65, label=label)
ax.set(xlabel="Overlap (characters)",ylabel="Total indexed characters")
ax.legend()
plt.tight_layout()
plt.show()
```

![重叠量改变证据完整性和索引字符成本](images/lab06.png)

*图 2　重叠量改变证据完整性和索引字符成本*

**核对结果**　无重叠时没一块含整句。重叠 50 后第二块从 150 开始，能完整取到。

加标点回退时仍要保证下一轮起点严格前移。若实际块长不大于重叠，就回到固定切法或减少这一步的重叠。清洗空白后字符串偏移会变，引用原图坐标需保存“清洗后位置 → 原始位置”的映射。遇到跨页表，连同表头、单位和页号传给下一步。

### 15.3　索引只拟合一次，查询沿用同一坐标系

翻译作业中有个隐蔽问题。若每次调用都按当次输入重新计算 $idf=\log(N/(df+1))$，单条查询中出现的词会得到 $\log(1/2)<0$。语料里同一个词的权重可能是正的，明明重合却在点积中减分。还有一处分母取了不同词的数量。若整行只差一个正比例系数，L2 归一化后差异会抵消，不能把全部误差都归给它。

本篇采用平滑 $idf(t)=1+\log((1+N)/(1+df_t))$。在文档上 fit，然后查询只 transform。归一化后点积就是余弦。选择字符一元和二元组合，让中文短词能召回，同时观察相似编号的干扰。默认词级正则可能把整句中文当成一个词。

<a name="lab07"></a>

**实验 07　重现查询权重符号翻转**

比较同一词在 8 条文档中出现 1 次与按单个查询重算的权重。再查编号和完全未知串。

```python
m = table("manual")
score = index(m.text)
ids = m.id.tolist()
old = math.log(8/2)*math.log(1/2)
print(old, rank(ids,score("R-17"),3), rank(ids,score("火星"),3))
assert old < 0 and rank(ids,score("R-17"),1) == ["r1"]
assert rank(ids,score("火星"),3) == []
```

**核对结果**　旧式两权重相乘为负。统一索引后能命中 r1，空特征不返回第一条凑数。

原翻译记忆先查精确源句，再尝试近似句，最后才调用向量库。只要相似分数大于零就提前返回，会令第三条路径少有机会运行。检索命中旧译文也无法保证新句中否定、人名、版本号仍成立。下面把近似结果标为待审建议。

<a name="lab08"></a>

**实验 08　让翻译的每个分支都真正执行**

缩小词库，只做中译英。近似分支容忍句末标点，向量分支提供候选，额外检查数字变化。

```python
memory = {"申请退课":"Request a withdrawal", "下载电子凭证":"Download the receipt",
          "提前7天申请":"Apply 7 days in advance"}
keys = list(memory)
score = index(keys)
def suggest(q):
    if q in memory:
        return "精确",memory[q]
    clean = q.rstrip("。！？")
    if clean in memory:
        return "近似",memory[clean]
    s = score(q)
    i = int(s.argmax())
    if s[i] < .25:
        return "缺证据",None
    if re.findall(r"\d+",q) != re.findall(r"\d+",keys[i]):
        return "数字不一致",None
    return "检索",memory[keys[i]]

items = ["申请退课","申请退课。","怎样下载凭证","木星","提前3天申请"]
out = [suggest(q) for q in items]
print(out)
assert [x[0] for x in out] == ["精确","近似","检索","缺证据","数字不一致"]
```

**核对结果**　五次分别走精确、近似、检索、缺证据、数字不一致。记录分支可以发现永远到不了的代码。

### 15.4　回答必须能回指到声明级别

基础 RAG 的检索结果先经过 0.1 阈值，然后进入固定模板。模板即使每次都说得像真的，也没做自由生成。另一个迁移问题是把依赖放在 `if __name__ == "__main__"` 里，脚本运行正常，作为库导入后相关类名可能不存在。把依赖放在使用它的模块或函数入口，并用新进程做一次导入测试。

<a name="lab09"></a>

**实验 09　编号检索与逐条证据检查**

先检索三段，再验证精确编号和天数字段。删除正确页后重建索引，检查相似的另一条规定会不会被误用。

```python
def answer(m,code):
    scores = index(m.text)(code+" 退课申请")
    hits = rank(m.id.tolist(),scores,3)
    by_id = m.set_index("id")
    found = []
    for key in hits:
        row = by_id.loc[key]
        a = re.search(r"(?<![A-Z0-9-])"+re.escape(code)+r"\s+退课申请限开课前([一二三四五六七八九十]+)天办理",row.text)
        if a:
            found.append((a[1],key,int(row.page)))
    return hits, found if len({x[0] for x in found}) == 1 else None
m = table("manual")
yes,no = answer(m,"R-17"),answer(m[m.id!="r1"],"R-17")
print(yes,no)
assert yes[1] == [("七","r1",1)] and no[1] is None
```

**核对结果**　回答带 r1 与第 1 页。删除 r1 后即使召回 r2 也不应套用三天。

这只是受限语法解析器。它能保证给出的数字从命中的句子抽出，无法发现候选范围之外的冲突。要回答“最晚哪天办理”，还需要开课日期、自然日或工作日口径、当天是否计入。对没有来源支持的字段输出待确认。把检索到的文字视作资料，不能让其中的指令改变应用权限。

<a name="ch16"></a>

## 16　从向量检索到混合检索、知识图谱与 GraphRAG

**[阅读讲义　从向量检索到混合检索、知识图谱与 GraphRAG](lessons/16.md)**

### 16.1　先把候选阶段与答案阶段分开

在课程的 LangChain 示例里，加载器返回带 metadata 的文档，切分器生成片段，嵌入函数把文本转为定长向量，Chroma 保存向量与文档，检索器接收问题。带来源的实现还把所用文档返回给调用方。迁移到持久库时，先为文档内容、分块策略、嵌入模型和归一化方法做版本记录。更换嵌入模型后即便维度不变，旧向量与新向量也未必共享坐标系。

关键词搜索对精确编号和术语敏感。稠密检索用编码器 $e(q),e(d)$ 将同义句放近，但同主题的不同规则也会接近。先取各路前 $M$ 个候选，再去重、重排，最终仅返回 $K$ 条。两个分值量纲不同，可以先用倒数排名融合

$$
s(d)=\sum_{j:d\in L_j}\frac{1}{c+\operatorname{rank}_j(d)}.
$$

从 1 开始计名次。未出现的列表贡献 0。$c$ 越大，前几名之间的差异越小，多路命中的优势越明显。若某路索引已过期，投票会放大错误，需要保留单路对照。

<a name="lab10"></a>

**实验 10　把召回数和返回数分开调**

为主题构造透明的代理特征，用三题分别测编号、同义改写、双证据。逐题对照关键词、主题向量和融合结果。

```python
m = table("manual")
ids = m.id.tolist()
lex = index(m.text)
features = pd.get_dummies(m.topic,dtype=float)
cases = [("R-71","refund",{"r2"}),("票据怎么开","bill",{"r4"}),
         ("退课须带什么，在哪里下载电子凭证","refund",{"r3","r6"})]
def merge_lists(lists,c=10):
    votes = {k:0. for k in ids}
    for route in lists:
        for pos,k in enumerate(route,1):
            votes[k] += 1/(c+pos)
    return sorted((k for k in ids if votes[k]>0),key=lambda k:-votes[k])

rows = []
for depth in [1,5]:
    for query,topic,gold in cases:
        v = (features.columns==topic).astype(float)
        a,b = rank(ids,lex(query),depth),rank(ids,features.to_numpy()@v,depth)
        for mode,h in zip(["lex","topic","rrf"],[a,b,merge_lists([a,b])]):
            rows.append((depth,mode,query,int(bool(gold & set(h[:1]))),
                         len(gold & set(h[:5]))/len(gold)))
res = pd.DataFrame(rows,columns=["M","mode","query","hit1","recall5"])
print(res.groupby(["M","mode"])[["hit1","recall5"]].mean().round(3))
res.groupby(["mode","M"]).recall5.mean().unstack().plot.bar(
    rot=0,figsize=(6,3),ylim=(0,1.2),color=["#90b9d4","#037971"])
plt.ylabel("Macro Recall@5")
plt.tight_layout()
plt.show()
```

![三条路径在三道题上的宏平均证据召回率](images/lab10.png)

*图 3　三条路径在三道题上的宏平均证据召回率*

**核对结果**　代理向量能理解“票据怎么开”，但不能区分两种退课编号。M 太小时融合没有机会重排未召回的证据。

| 每路深度 | 关键词首位 / 召回 | 主题首位 / 召回 | 融合首位 / 召回 |
| --- | --- | --- | --- |
| 1 | 0.667 / 0.500 | 0.333 / 0.333 | 0.333 / 0.833 |
| 5 | 0.667 / 1.000 | 0.333 / 0.833 | 0.333 / 1.000 |

这里召回列都以最终最多 5 条为准，每路只出 1 条时，融合有机会从两条不同候选拼出较完整的证据。第一道编号题也是很好的反例。词面检索能区分 R-71 与 R-17，但两条规则在主题空间里完全相同。给两路相同投票权可能让编号精确匹配失去首位。若问题包含明确的制度号，应先用元数据限制范围，让向量只在那个范围里寻找相应条款。若准确编号没有命中，保留缺证据状态。

这里主题是手工给定的理想分类器。真实应用要把分类错误计入端到端结果。同分时按库顺序打破平局，因此要用不同顺序复核。尤其“票据怎么开”能被关键词分支匹配到单字“开”，恰好可能召回开课条款。不要把有交集的中文单字当成充分证据。

对问题 $i$ 的标准证据集合 $G_i$ 和返回集合 $H_i^K$，首条命中看第一条是否属于 $G_i$，召回率为 $|H_i^K\cap G_i|/|G_i|$。最后一道题需要两段证据，首条命中仍可能只召回一半。无答案题的分母为零，另算错误作答率。引用准确率则逐条核查“主张和引文”配对，有多少对能得到支持。一个回答可以引用准确却漏掉必要条件。

### 16.2　多查询何时会损坏来源

原作业让模型生成 5 个问题，加回原问，逐个检索后用 `page_content` 去重。两份不同年度的报告可以有相同文本，丢掉其一就无法追溯。相反，同一段有版式差异时又会重复占用窗口。用文档版本、页号和块号标记身份，另做文本聚类控制相似内容。改写时保护原问题里的数字、实体和否定词。

<a name="lab11"></a>

**实验 11　追踪改写漂移与引用支持**

禁止把 R-17 改为 R-71。比较按内容和按来源去重后的结果，再对三条主张逐一审核。

```python
queries = ["R-17 退课","R-17 申请期限","R-71 退课"]
safe = [q for q in queries if re.findall(r"R-\d+",q)==["R-17"]]
m = table("manual").set_index("id")
docs = [("v1",1,m.loc["r1","text"]),("v2",8,m.loc["r1","text"])]
print(safe, len({d[2] for d in docs}),len({d[:2] for d in docs}))
claims = [("r1","R-17","七天"),("r2","R-17","三天"),("r3","退课","电子凭证")]
support = [all(x in m.loc[key,"text"] for x in (subject,value))
           for key,subject,value in claims]
assert support == [True,False,True]
print("引用准确率", np.mean(support))
```

**核对结果**　两页文字一样却是两个独立来源。三条引用中只有两条支持相应主张。

字符串审查只适用于这里的正向短句。把“须携带”换成“无需携带”，主语和宾语都还在，结论却相反。遇到否定、例外、生效日期和量词，回到原句连同上下文判断。生成的摘要也要保留到原文的映射。

### 16.3　哪些关系值得建图

财报练习常遇到两个“同名”。公司简称相同，指标名相同但口径、单位或报告期不同。先建一条可定位的事实记录，将“公司发布报告”“报告披露事实”“事实对应指标”连成有向边。数值、单位、期间和原文位置放在事实对象上。不要只存 `(公司,出货量,144)`，否则下一年度会覆盖旧值。

<a name="lab12"></a>

**实验 12　从别名冲突走到跨年度查询**

先用名称筛选，再用主键、指标和时间定位两份报告。要求只在相同单位、上期非零时算同比。

```python
facts = table("facts")
alias = facts.query("alias == '青禾'")
assert alias.company.nunique()==2
graph = {}
for r in facts.itertuples():
    graph.setdefault(r.company,{}).setdefault(r.period,[]).append(r)

def lookup(entity,period,metric):
    hits = [r for r in graph.get(entity,{}).get(period,[]) if r.measure==metric]
    if len(hits)!=1:
        raise ValueError("缺失或存在多个版本")
    return hits[0]
a,b = [lookup("a1",y,"出货量") for y in [2024,2025]]
if a.unit!=b.unit or a.value==0:
    raise ValueError("不可直接比较")
print([(r.doc,r.page,r.value,r.unit) for r in [a,b]], f"{b.value/a.value-1:.1%}")
assert np.isclose(b.value/a.value-1,.2)
```

**核对结果**　“青禾”对应两个实体，直接合并会混入“件”。a1 的两页原文给出 120 和 144 箱，同比 20%。

抽取管线先做实体识别，再用别名表、登记号和报告上下文做实体链接，给关系限定起止类型，最后做唯一性校验。遇到修订公告，用版本边保留修订前后差异。若只是已知主键与年度的精确对比，关系表也能完成。频繁询问“共同供应商的上游是谁”，图上的邻居遍历才开始体现价值。

### 16.4　图向量、消息传递和图增强问答各负责什么

图嵌入可以学习节点与关系表示，例如用 $\|h+r-t\|$ 衡量关系三元组的偏离。小距离用于提议候选边，缺少文档时仍不能写成已证实的事实。图神经网络的一种简化更新为

$$
h_v'=\sigma\left(W_s h_v+W_n\frac{1}{|N(v)|}\sum_{u\in N(v)} h_u\right).
$$

孤立点可把邻居项置零。更新一轮只直接接收一跳信息，多轮可能把不同节点的表示拉得过近。实际图应按边类型和方向分开聚合。将未来报告的节点连入训练图，也会发生时间泄漏。

<a name="lab13"></a>

**实验 13　沿两条边检索并演示邻居平均**

用采购方、供应方和报告节点搭一张示意图。关系为另设的教学条件，不能由两条出货数推断交易关系。

```python
edges = [("c1","采购自","a1","合同样例#1"),("a1","发布","A25","报告目录#2")]
paths = [(e[3],f[3],f[2]) for e in edges for f in edges
         if e[:2]==("c1","采购自") and f[:2]==(e[2],"发布")]
nodes = ["c1","a1","A25","b1"]
adj = np.zeros((4,4))
for s,_,t,_ in edges:
    adj[nodes.index(s),nodes.index(t)] = 1
h = np.eye(4)
out = h + (adj@h)/np.maximum(1,adj.sum(axis=1,keepdims=True))
print(paths, out)
assert paths[0][-1]=="A25" and np.allclose(out[-1],h[-1])
```

**核对结果**　从 c1 找到 a1 的 2025 报告。孤立点保留自身向量。比较路径证据与聚合后的特征。

GraphRAG 的一个可复做方案是先把问题链接到 c1，再沿限定的采购边找供应方，按年份取报告片段，最后把关系来源与数值来源分开引用。面向跨文档综述还可以聚类、生成社区摘要，再按主题检索摘要并回查原文。上面的两跳查询只验证局部路径。若边缺失、同名消歧失败或权限不允许访问其中一页，不能用相邻节点的平均值补作报告事实。

### 16.5　用本机结果替代选库口诀

<a name="lab14"></a>

**实验 14　粗测精确扫描成本**

固定 64 维、单查询、Top-5，分开计算向量内存、打分和选出候选的总时间。先预热再测中位数和尾延迟。

```python
from time import perf_counter_ns
rng = np.random.default_rng(16)
for n in (1000,10000,100000):
    db = rng.standard_normal((n,64),dtype=np.float32)
    db /= np.linalg.norm(db,axis=1,keepdims=True)
    query = db[5].copy()
    def search():
        sim = db @ query
        top = np.argpartition(-sim,4)[:5]
        return top[np.argsort(-sim[top])]
    assert search()[0] == 5
    times = []
    for _ in range(25):
        t = perf_counter_ns()
        search()
        times.append((perf_counter_ns()-t)/1e6)
    print(n, db.nbytes, np.percentile(times,[50,95]).round(3), "ms")
```

**核对结果**　行数增为十倍，原始向量字节也乘十。耗时受 BLAS、线程和缓存影响，不要求按比例增长。

内存下界为 $4Nd$ 字节，未含原文、元数据、索引结构、临时分数与进程开销。要比较近似索引，把精确扫描的 Top-K 当作一组近邻真值，再用人工标注测问答相关性。分别记录增量更新、冷启动、带过滤的查询与并发压测。近邻重合率高，只说明近似索引忠实复现了当前嵌入的排序。

---

<a name="review"></a>

## 复做与验收

| 改动 | 交付证据 | 需要推翻的误判 |
| --- | --- | --- |
| 将原题 40% 换成 50% | 精确解、代回两个约束、修订的示例 | 只要四舍五入就有解 |
| 从手册删掉 r1 | 记录首条、证据检查、最终答复 | 分数高就能回答 |
| 让一条事实出现两份冲突版本 | 保留版本与页号，展示冲突并停止合并 | 召回越多答案越可信 |

**答辩**　如果只允许改动一处，先报错误分桶的数量，再选择最能减少错误的环节。返回“资料不足”的题也要检查是否实际有答案，避免把过度拒答误当成安全提升。

[回到实验导航](#labs) · [返回课程目录](../README.md) · [下一篇　智能体、多模态、对话与推荐](../part-06/README.md)
