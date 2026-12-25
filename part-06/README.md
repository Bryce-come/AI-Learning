# 第六篇　智能体、多模态、对话与推荐

[AI 学习笔记](../README.md)　/　[上一篇](../part-05/README.md)　·　[实验手册](exercises.ipynb)　·　[配套数据](data/README.md)　·　[复做与验收](#review)

“已经落子”“文件读过了”“已订餐”都能写成一句自然的回复。怎样知道它们真的发生过？本篇让棋盘、文件字节、会话和观看记录分别给出可核对的证据，再看语言模型能在哪一步帮忙。

### 先读分章讲义

每章可单独阅读。左列是概念、公式推导和项目解读，右列可跳到本页的代码与实验。

| 章节讲义 | 读完要能回答 | 对照实践 |
| --- | --- | --- |
| [17　工具调用、ReAct 与可复用 Skill](lessons/17.md) | 一次重试怎样保证只落一子？地图超时时还能做哪些事？ | [原理与实验](#ch17) |
| [18　CLIP、图文检索与多模态工具](lessons/18.md) | 为什么图文点积没变，同一标签的概率却变了？ | [原理与实验](#ch18) |
| [19　多模态数据分析助手的故障定位](lessons/19.md) | 从一条房价记录如何查到视觉消息和最终报告？ | [原理与实验](#ch19) |
| [20　任务型对话、状态管理与开放域聊天](lessons/20.md) | 用户改城市、取消或换任务后，该保留什么？ | [原理与实验](#ch20) |
| [21　协同过滤、内容推荐与混合排序](lessons/21.md) | 怎样算出物品邻居、融合内容分，并按时间验收？ | [原理与实验](#ch21) |

<a name="labs"></a>

### 实验导航

[01 用四条轴判断胜负](#lab01) · [02 先取胜，再防守](#lab02) · [03 重试、冲突和房间隔离](#lab03) · [04 用边界时刻验证报价](#lab04) · [05 地图超时如何终止](#lab05)

[06 双向检索与行列复核](#lab06) · [07 重复标签与打乱配对](#lab07) · [08 用附件标识解析中文请求](#lab08)

[09 同一组数从 CSV 和 XLSX 读入](#lab09) · [10 从质量检查到导出的最小报告](#lab10) · [11 PNG 字节有没有真的发给模型](#lab11) · [12 在 H 行模拟小数点错位](#lab12)

[13 导入语料并核对短句偏差](#lab13) · [14 两个会话交错纠错](#lab14) · [15 拦截歧义、否定与误确认](#lab15)

[16 用集合核对矩阵的一格](#lab16) · [17 给 u1 的推荐附上可验证的理由](#lab17) · [18 对照命中、覆盖与多样性](#lab18)

<a name="setup"></a>

## 使用说明与公共准备

[下载完整仓库](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)，解压后按[环境说明](../README.md#run)安装 `part-06/requirements.txt`。从仓库根目录或 `part-06` 运行。先执行一次下面的准备块，随后可以独立复做任意实验。

棋局、家政、图文特征、对话和电影记录均为课堂任务的缩小样例。表格与图表来自第一篇房价数据的前 8 行。实验在本地验证控制逻辑与数据通路，不发通知、不下订单，也不调用在线模型。

```python
from pathlib import Path
import json, math, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)

ROOT = Path("part-06") if Path("part-06/data").is_dir() else Path(".")
DATA = ROOT / "data"
assert (DATA / "pairs.csv").is_file(), "请从仓库根目录或 part-06 运行"

def table(name):
    return pd.read_csv(DATA / (name + ".csv"), encoding="utf-8-sig")

def aligned():
    d = table("pairs")
    def enc(cols):
        x = torch.tensor(d[cols].to_numpy(), dtype=torch.float32)
        return F.normalize(x, dim=1)
    return enc(["i1","i2","i3"]), enc(["t1","t2","t3"])

def history(cut=5):
    e = table("events").sort_values("day", kind="stable")
    train = e[e.day < cut].drop_duplicates(["user","item"],keep="last")
    test = e[e.day >= cut].drop_duplicates("user")
    return train,test

def signals(train,user):
    catalog = table("movies").set_index("id")
    ratings = train.pivot(index="user",columns="item",values="rating")
    ratings = ratings.reindex(columns=catalog.index).fillna(0)
    if user not in ratings.index:
        return pd.DataFrame(columns=["cf","content"],dtype=float)
    x = (ratings.values>0).astype(float)
    gram = x.T @ x
    size = np.sqrt(np.diag(gram))
    sim = gram / np.maximum(1,np.outer(size,size))
    np.fill_diagonal(sim,0)
    f = pd.get_dummies(catalog,dtype=float).to_numpy()
    f /= np.linalg.norm(f,axis=1,keepdims=True)
    r = ratings.loc[user].to_numpy()
    profile = r @ f / r.sum()
    content = f @ profile / max(np.linalg.norm(profile),1e-12)
    raw = pd.DataFrame({"cf":r@sim,"content":content},index=catalog.index)
    return raw.loc[r==0]

def recommend(train,user,alpha=.6,k=2):
    if not 0<=alpha<=1 or k<1:
        raise ValueError("权重或条数超界")
    def norm(s):
        p = s[s>0]
        if p.empty:
            return s*0.
        if p.max()==p.min():
            return (s>0).astype(float)
        return ((s-p.min())/(p.max()-p.min())).clip(lower=0)
    raw = signals(train,user)
    score = alpha*norm(raw.cf)+(1-alpha)*norm(raw.content)
    valid = (alpha*raw.cf+(1-alpha)*raw.content)>0
    return score[valid].sort_values(ascending=False,kind="stable").head(k)
```

---

<a name="ch17"></a>

## 17　工具调用、ReAct 与可复用 Skill

**[阅读讲义　工具调用、ReAct 与可复用 Skill](lessons/17.md)**

### 17.1　谁决定下一步，谁认定成功

家政计费的顺序清楚，按项目与时长选基础价、按预约时刻算附加费、生成待确认报价。这里用固定工作流很容易测试。若用户只说“帮我看看附近能否派单”，信息可能缺少日期、地址或服务内容。可以让模型根据目前的观察选择追问、查地址或算价。

ReAct 循环的可观察部分是**选择动作 → 校验并执行 → 返回观察 → 再决定是否继续**。令状态为 $s_t$，动作为 $a_t$，工具返回 $o_t$。控制器执行 $s_{t+1}=T(s_t,a_t,o_t)$。允许动作集合、步数、超时和终止条件由程序决定。模型说“完成”时仍要验证回执。日志只需记录必要的参数摘要、动作、观察类型、错误和版本，不要求保存内部推理。

| 层 | 以“查空位后预约”为例 | 应由谁测试 |
| --- | --- | --- |
| 函数及参数定义 | 门店编号、人数、时区、时间范围 | 工具作者测试类型、缺参、错误码 |
| Skill 操作说明 | 先查，再出草稿，确认后才允许写入 | 业务方测试完整流程和停止条件 |
| MCP 接入 | 让客户端发现工具、获取参数约定并发起调用 | 集成方测试版本、身份、超时与返回值 |
| 控制器 | 限制可访问门店，验证确认与执行结果 | 服务方测试权限、重复调用、恢复 |

把同一个函数接入另一个客户端时，函数签名可能没变，但确认界面、登录身份和重试策略都可能改变。权限检查必须留在能执行动作的服务端。

### 17.2　从单个全局棋盘到按房间隔离

旧版五子棋工具通过单个全局实例取得当前棋盘。两个房间同时调用，后创建的房间可能重置前一个房间。新版封装已经开始解析房间和坐标，也增加了异常包装。将自由文本变成结构化参数后还需校验范围，尤其 Python 的负下标能悄悄落在另一端。

<a name="lab01"></a>

**实验 01　用四条轴判断胜负**

15×15 棋盘，零起始坐标。沿水平、竖直和两条对角线从最后一子向两端数。约定五连及以上即胜，不包含禁手。

```python
def win(board,r,c):
    if not (0<=r<15 and 0<=c<15) or not board[r,c]:
        return False
    for dr,dc in [(0,1),(1,0),(1,1),(1,-1)]:
        n = 1
        for sign in (-1,1):
            x,y = r+sign*dr,c+sign*dc
            while 0<=x<15 and 0<=y<15 and board[x,y]==board[r,c]:
                n += 1
                x,y = x+sign*dr,y+sign*dc
        if n>=5:
            return True
    return False

b = np.zeros((15,15),int)
for i in (0,1,3,4):
    b[i,4-i]=1
assert not win(b,2,2)
b[2,2]=1
print(win(b,2,2))
assert win(b,2,2) and not win(b,-1,0)
```

**核对结果**　中间补一子能连接两侧，反斜向也算。无合法落子时返回 False。

若已知最后一子，只须检查经过它的四条线。长度为 $n$ 的棋盘，最坏扫描量为 $O(n)$。若局面来自存档，不能假定上一步合法，需另外校验执子数、轮次和胜负状态。

<a name="lab02"></a>

**实验 02　先取胜，再防守**

取棋盘的一个横向截面。每个候选都在副本上试落，比较只堵对手与优先取胜的区别。

```python
def choose(row,me):
    for piece in (me,3-me):
        for j,x in enumerate(row):
            if x:
                continue
            trial = row.copy()
            trial[j] = piece
            if any(all(v==piece for v in trial[i:i+5])
                   for i in range(max(0,j-4),min(j,len(row)-5)+1)):
                return j
    return None

row = [1,1,1,1,0,1,2,2,2,2,0]
print(choose(row,1),choose([0,0]+row[2:],1))
assert choose(row,1)==4 and choose([0,0]+row[2:],1)==10 and row[4]==0
```

**核对结果**　双方各有一个机会时选位置 4。删除自己的连四后选 10。试落不改变原始棋盘。

这段策略只处理一步战术。若对手有两个不同的必胜点，封住一个可能仍输。扩展时用完整棋盘的 win 替换横向检查，按威胁与活三等规则评分，再比较不同搜索深度的胜率和每步延迟。棋盘合法性服务应独立于策略，方便换策略后沿用原测试。

<a name="lab03"></a>

**实验 03　重试、冲突和房间隔离**

将一次写入标识为房间加请求号，并记住相应载荷。先查重复，再检查版本。仅演示一次落子事务的入口。

```python
rooms,receipts = {},{}
def move(room,req,version,r,c):
    if not all(type(x) is int for x in [version,r,c]) or not (0<=r<15 and 0<=c<15):
        return "INVALID"
    key,payload = (room,req),(version,r,c)
    if key in receipts:
        old,result = receipts[key]
        return result if old==payload else "CONFLICT"
    moves = rooms.setdefault(room,[])
    if len(moves)!=version or (r,c) in moves:
        return "STALE_OR_TAKEN"
    moves.append((r,c))
    result = (room,len(moves))
    receipts[key] = (payload,result)
    return result

first = move("A","m",0,0,0)
assert move("A","m",0,0,0)==first
assert move("A","m",0,1,0)=="CONFLICT"
assert move("A","n",1,-1,0)=="INVALID"
assert move("B","m",0,0,0)==("B",1)
assert move("A","z",0,1,1)=="STALE_OR_TAKEN"
print(rooms)
```

**核对结果**　重复请求返回原回执，坐标不同的同号请求报冲突。A、B 都能落在原点，负坐标不改变版本。

这个字典模拟串行执行。多进程必须把校验版本、执子权限、胜负终止、写入和保存回执放在同一事务里。用唯一键约束房间与请求号，同时绑定操作者。请求超时可能发生在提交之后，先查原回执，别换号再试。

### 17.3　家政派单的两种日期

课程里的费用工具按 19:00 含、22:00 不含判断夜费，节假日碰到周末只加一次。原实现从当前日期判断周末，还会在时间解析失败时默认白天。若周五下单约周六上门，这两个选择都可能少收。修订版显式接收预约时间与已核实的节假日标记，表内金额为演示整数。

<a name="lab04"></a>

**实验 04　用边界时刻验证报价**

基础价两小时内 80，超过两小时按每小时 40 计全程。夜间加 15，周末或假日加 20。

```python
from datetime import datetime
def quote(when,hours,holiday):
    dt = datetime.strptime(when,"%Y-%m-%d %H:%M")
    if type(hours) is not int or hours<1 or type(holiday) is not bool:
        raise ValueError("请核对时长或日历")
    base = 80 if hours<=2 else hours*40
    return base+15*(19<=dt.hour<22)+20*(dt.weekday()>=5 or holiday)
costs = [quote("2025-03-08 "+t,2,True) for t in ["18:59","19:00","21:59","22:00"]]
print(costs)
assert costs == [100,115,115,100] and quote("2025-03-07 12:00",3,False)==120
```

**核对结果**　同一天 18:59、19:00、21:59、22:00 分别为 100、115、115、100。假日与周末重合也只加一次。

<a name="lab05"></a>

**实验 05　地图超时如何终止**

脚本模拟工具选择和观察，最多两次只读查询。一次超时后恢复与连续超时应走不同分支。

```python
def dispatch(observations,limit=2):
    log = []
    for value in observations[:limit]:
        try:
            if value is None:
                raise TimeoutError
            if not value.strip():
                return "需补充地址",log
            log.append(("lookup","ok"))
            return "待确认草稿："+value,log
        except TimeoutError:
            log.append(("lookup","timeout"))
    return "未派单，等待核实",log
print(dispatch([None,"示例站"]),dispatch([None,None,"示例站"]))
assert dispatch([None,None,"示例站"])[0].startswith("未派单")
```

**核对结果**　只有拿到站点才能生成包含站点的待确认草稿。两次超时后不派单、不虚构地点。

统一错误包装的意义在于区分参数不合法、权限不足、暂时不可用与写入结果未知。只给一个“调用失败”字符串，控制器无法判断该追问还是查回执。日志中用订单代号代替详细地址，生成通知文案与真正发送分属两个动作。

<a name="ch18"></a>

## 18　CLIP、图文检索与多模态工具

**[阅读讲义　CLIP、图文检索与多模态工具](lessons/18.md)**

### 18.1　同一个矩阵，两种问法

CLIP 作业的两处核心变量是 `logits_per_image` 和 `logits_per_text`。图像编码器输出 $X\in\mathbb R^{m\times d}$，文本编码器输出 $Y\in\mathbb R^{n\times d}$。每行独立归一化，计算

$$
S_{ij}=\frac{x_i^\top y_j}{\tau\|x_i\|_2\|y_j\|_2}.
$$

温度 $\tau>0$，越小分布越尖。第 $i$ 行是在给定图像下对文本打分，第 $j$ 列是在给定文本下对图像打分。作业两边都用 `softmax(dim=1)`，原因在于第二个输出已经转置。通常 $\operatorname{softmax}(S)^\top$ 与 $\operatorname{softmax}(S^\top)$ 不相等，因为分母对应不同集合。

<a name="lab06"></a>

**实验 06　双向检索与行列复核**

取三张图、两个标签，先看矩阵形状再求最大值。用非方阵暴露维度写反的错误。

```python
i,t = aligned()
s = i@t[:2].T/.25
p,q = s.softmax(1),s.T.softmax(1)
print(p.argmax(1),q.argmax(1))
assert p.shape==(3,2) and q.shape==(2,3) and not torch.allclose(p.T,q)
fig,axes = plt.subplots(1,2,figsize=(7,3))
for ax,z,title in zip(axes,[p,q],["Image to text","Text to image"]):
    ax.imshow(z,cmap="Blues",vmin=0,vmax=1)
    for (a,b),v in np.ndenumerate(z.numpy()):
        ax.text(b,a,f"{v:.2f}",ha="center",va="center",color="white" if v>.6 else "black")
    ax.set(xticks=range(z.shape[1]),yticks=range(z.shape[0]),title=title)
plt.tight_layout()
plt.show()
```

![同一批相似度在两个方向上条件化](images/lab06.png)

*图 1　同一批相似度在两个方向上条件化*

**核对结果**　一边 3 行，一边 2 行。图丙在缺少“船”时仍会被迫选一个标签。

### 18.2　训练分母里的负例

若每个 batch 有 $B$ 对一一配对的图文，第 $i$ 张图的正确描述在第 $i$ 列。双向损失为

$$
\mathcal L=-\frac{1}{2B}\sum_i
\left[\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}}+
\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}\right].
$$

第一项让图像选中匹配文本，第二项让文本选回图像。若两张图共用“猫”这一正确描述，把另一张也当负例会制造错误监督。可以按多正例定义分子，评测时用允许的标签集合。

<a name="lab07"></a>

**实验 07　重复标签与打乱配对**

先比较正确和错位标签的对称损失，再在候选集中复制第一条文本。

```python
i,t = aligned()
s = i@t.T/.2
def loss(a):
    goal = torch.arange(len(a))
    return (F.cross_entropy(a,goal)+F.cross_entropy(a.T,goal))/2
p = s[0].softmax(0)[0]
extra = torch.cat([s[0],s[0,:1]]).softmax(0)
print(loss(s).item(),loss(s.roll(1,1)).item(),p.item(),extra[0].item())
assert loss(s)<loss(s.roll(1,1)) and torch.isclose(extra[0],p/(1+p))
```

**核对结果**　错位损失更大。相同点积被两个同名候选分走概率，单个标签的概率接近减半。

一个类别的相对概率很高，仍可能所有标签都不适合。开放集任务要用留出集设计未知类别、相似度门槛和人工复核。检索给已有候选打分，视觉问答要读图回答具体问题，扩散模型从噪声逐步还原符合条件的样本。图中金额应走 OCR 或表格核验，不能用“最像票据”证明金额正确。

### 18.3　新版工具清单与实际函数要一起测

旧工具把文件处理和模型调用写在函数里。新版将 `analyze_image`、`compare_images`、`extract_text_ocr` 等能力写成规格。比较两张图需要两个不同参数名，单图只需 `image_path`。规格能被客户端读到，并不保证函数仍接收这些字段。中文指令还会包含“上面这张图”，直接把这句话当作路径会导致找不到文件。

<a name="lab08"></a>

**实验 08　用附件标识解析中文请求**

只接受本次会话已有附件。检查工具必填参数与实现签名，替换占位符时拒绝空附件和多义情况。

```python
import inspect
def extract_text_ocr(image_path):
    return {"queued":image_path.name}
required = {"image_path"}
assert set(inspect.signature(extract_text_ocr).parameters)==required
def resolve(identifier,files):
    if identifier=="上面这张图" and len(files)==1:
        identifier = next(iter(files))
    if identifier not in files or not files[identifier].is_file():
        raise ValueError("请重新指定附件")
    return files[identifier]
pic = DATA/"homes.png"
print(extract_text_ocr(resolve("上面这张图",{"房价图":pic})))
for ref,registry in [("上面这张图",{}),("上面这张图",{"甲":pic,"乙":pic}),("示例.png",{"甲":pic})]:
    try:
        resolve(ref,registry)
    except ValueError:
        continue
    raise AssertionError("不应解析成功")
```

**核对结果**　唯一附件解析成功。零张、两张和未登记路径都会被拦截，示例没有运行 OCR。

注册表应由服务生成，键绑定会话，值映射到受控存储对象。若识别的是中文扫描页，还要按第五篇对照原文核验易混字符。附件排队、解码成功、OCR 成功、回答引用四个状态需分别记录。

<a name="ch19"></a>

## 19　多模态数据分析助手的故障定位

**[阅读讲义　多模态数据分析助手的故障定位](lessons/19.md)**

### 19.1　先复现用户能指出的一个数字

课堂作业记录 PNG、XLSX 读取失败。后续接口里已有两条处理路径，控制器的修复示例又解决了消息路由。三个版本针对不同环节。排查时把“读不了 Excel”改成可验证的需求，例如“上传附件后，指出样本 A 的 PRICE 并给出处”。已知答案为 4.526，单位沿用原数据，不能把它写成 4.526 美元。

![含八个房价样本和标注数值的输入图](data/homes.png)

| 检查位置 | 最少留什么 | 常见原因 |
| --- | --- | --- |
| 收件 | 附件 ID、长度、声明类型 | 文件流已读到尾部 |
| 解码 | 检测类型、工作表列表、图像宽高 | 只读到说明页，扩展名与内容不同 |
| 提取 | 行列数、关键行、缺失和类型 | 清洗后丢行，数字被读成字符串 |
| 模型入参 | 用户消息中的内容类型与证据字段 | 只带了文件名，摘要只保留均值 |
| 导出 | 报告原值、单位、来源位置 | 舍入过早，复用了上一轮的图 |

<a name="lab09"></a>

**实验 09　同一组数从 CSV 和 XLSX 读入**

从原始字节读取，列出所有工作表。对照默认第一张与指定的 homes 表，再逐列核对数值。

```python
from io import BytesIO
a = pd.read_csv(BytesIO((DATA/"homes.csv").read_bytes()))
buf = (DATA/"homes.xlsx").read_bytes()
with pd.ExcelFile(BytesIO(buf),engine="openpyxl") as book:
    print(book.sheet_names,book.parse(0).columns.tolist())
    b = book.parse("homes")
pd.testing.assert_frame_equal(a,b,check_dtype=False)
assert len(a)==8 and a.set_index("code").at["A","PRICE"]==4.526
print(len(buf),a.shape)
```

**核对结果**　默认读到 notes 列。指定工作表后两张表的 8 行内容相同。

只拿到均值 3.32125 不能反解 A 的数值。接口把分析结果中的 `compact_summary` 交给下一步，如果问题指向某一行，需要保留该行或开放有权限的行查询工具。只发前几行也会让靠后的样本失去证据。

<a name="lab10"></a>

**实验 10　从质量检查到导出的最小报告**

构造一个问 H 的请求，把答案所需的行放入摘要，做一次 JSON 导出与回读。传入空、损坏和缺列文件确认失败路径。

```python
from io import BytesIO
def compact(raw,key):
    try:
        df = pd.read_csv(BytesIO(raw),encoding="utf-8-sig")
        if not {"code","PRICE"} <= set(df) or df.empty or df.code.duplicated().any():
            raise ValueError("缺列、空表或重复主键")
        price = pd.to_numeric(df.PRICE,errors="raise")
        if not np.isfinite(price).all() or key not in set(df.code):
            raise ValueError("缺值或未找到样本")
    except (ValueError,UnicodeError,pd.errors.ParserError) as exc:
        return {"ok":False,"reason":type(exc).__name__}
    return {"ok":True,"rows":len(df),"mean":float(price.mean()),
            "evidence":{"code":key,"PRICE":float(price[df.code==key].iloc[0]),
                        "source":"homes.csv"}}
report = json.loads(json.dumps(compact((DATA/"homes.csv").read_bytes(),"H")))
print(report)
assert report["evidence"]["PRICE"] == 2.414
for raw in [b"",b"\xff\xfe",b"code,other\nA,1"]:
    assert not compact(raw,"A")["ok"]
```

**核对结果**　H 的 2.414 不能从首行推出。三个错误样本均显式失败，正常报告能还原来源。

<a name="lab11"></a>

**实验 11　PNG 字节有没有真的发给模型**

验证文件类型，按视觉消息构造内联数据，逆向解码检查字节一致。把人工读图结果与表格关联。

```python
from io import BytesIO
from PIL import Image
import base64
raw = (DATA/"homes.png").read_bytes()
with Image.open(BytesIO(raw)) as im:
    assert im.format=="PNG"
    print(im.size)
    im.verify()
url = "data:image/png;base64,"+base64.b64encode(raw).decode("ascii")
message = {"role":"user","content":[{"type":"text","text":"A 的 PRICE 是多少？"},
            {"type":"image_url","image_url":{"url":url}}]}
prefix,payload = message["content"][1]["image_url"]["url"].split(",",1)
assert prefix=="data:image/png;base64" and base64.b64decode(payload,validate=True)==raw
observed = {"A":4.526}
assert table("homes").set_index("code").at["A","PRICE"] == observed["A"]
print(prefix,len(raw),len(payload))
```

**核对结果**　字节一致仅证明消息构造正确。最后一步采用人工标注，未测模型读图准确率。

Base64 每三个字节编码为四个字符，编码长度为 $4\lceil n/3\rceil$。要检查网关是否截断、模型是否接受该内容类型、控制器是否在拼接历史时只保留纯文本。不要在普通日志里打印整段编码。若问题改为“A 的房龄”，PNG 不含这个字段，应请求表格。这个反例可以查出系统是否暗中使用了其他附件或历史答案。

### 19.2　离群标记和报告事实分开

四分位距 $IQR=Q_{.75}-Q_{.25}$。用 $[Q_{.25}-1.5IQR,Q_{.75}+1.5IQR]$ 标记可疑点。这个规则只提供复核线索。极端值既可能是录入单位错了，也可能是样本分布的合理尾部。必须记录原值和处理理由。

<a name="lab12"></a>

**实验 12　在 H 行模拟小数点错位**

用未污染参考数据确定边界，再将 H 放大十倍。按同一组边界检查两份表，并保留原始行。

```python
f = table("homes")
x = f.PRICE.copy()
q1,q3 = x.quantile([.25,.75])
lo,hi = q1-1.5*(q3-q1),q3+1.5*(q3-q1)
y = x.copy()
y[f.code=="H"] *= 10
print(lo,hi,f.code[~x.between(lo,hi)].tolist(),f.code[~y.between(lo,hi)].tolist())
assert y.iloc[-1]>hi and x.iloc[-1]==2.414
fig,ax = plt.subplots(figsize=(6,3))
ax.axhspan(lo,hi,color="#ccede3",label="Reference interval")
ax.scatter(f.code,y,color="#cf603b",label="Incoming")
ax.scatter(f.code,x,facecolors="none",edgecolors="#14597c",s=85,label="Original")
ax.set_ylabel("PRICE")
ax.legend()
plt.tight_layout()
plt.show()
```

![参考区间与错位后的样本 H](images/lab12.png)

*图 2　参考区间与错位后的样本 H*

**核对结果**　新错误会被标出。对照污染前的标记可看出，小样本下原先的 A 也值得检查。

**交付检查单**　保留基准图、工作表名、行标识、导出的结构化证据以及最终文字。给同一请求做“只有表”“只有图”“表和图冲突”三种回归。前两种应回答 A，第三种应列出来源差异并请求确定版本。合并路径时，禁止静默用旧附件顶替本次失败的输入。

<a name="ch20"></a>

## 20　任务型对话、状态管理与开放域聊天

**[阅读讲义　任务型对话、状态管理与开放域聊天](lessons/20.md)**

### 20.1　三段程序要能单独测试

NLU 从一句话提取意图和槽位。对话管理器 DM 持有任务状态，处理纠错、确认、取消和动作结果。NLG 只把状态与动作结果转成回复。原语料增强版先用规则，未识别时再算字符相似度。默认阈值 0.45 还可能被数据集配置覆盖。查线上错分时要取实际生效的配置。

<a name="lab13"></a>

**实验 13　导入语料并核对短句偏差**

复现字符匹配加包含关系奖励。测试低信息量的单字和没见过的问句。

```python
from difflib import SequenceMatcher
sentences = table("utterances")
def detect(text):
    q = text.strip().lower()
    if "天气" in q:
        return "weather",1.
    best = ("unknown",0.)
    for row in sentences.itertuples():
        s = row.utterance.lower()
        v = SequenceMatcher(None,q,s).ratio() if q else 0.
        if q and (q in s or s in q):
            v = max(v,.55+.2*min(len(q),len(s))/max(len(q),len(s)))
        if v>best[1]:
            best = row.intent,v
    return best if best[1]>=.45 else ("unknown",best[1])
for q in ["北京天气","订","会下雨吗","银河旋臂",""]:
    print(q,detect(q))
assert detect("订")[0]=="meal" and detect("")[0]=="unknown"
```

**核对结果**　单个“订”也能越过 0.45，说明阈值无法代替槽位确认。陌生句应走澄清。

字符匹配可以看成 $2M/(|a|+|b|)$，$M$ 为匹配块总长度。它对字面相似敏感，对否定很弱。“不想订餐”和“想订餐”字面非常近。取消、否定和纠错需优先识别，不能等相似度模型替你执行。

### 20.2　用补丁更新槽位

若用户只改城市，旧的时间应保留。用户切到天气，不能自动复用订餐时间。将会话状态拆成活动任务、槽位、待确认内容和外部回执。对同一意图，仅用本轮明确给出的字段覆盖旧值。改变任一关键字段后之前的确认失效。

<a name="lab14"></a>

**实验 14　两个会话交错纠错**

把 parse、状态更新和文案生成分开。A 改地点、时间，再取消。B 独立查天气。

```python
states = {}
def parse(text):
    intent = ("cancel" if "取消" in text else "meal" if "订餐" in text
              else "weather" if "天气" in text else None)
    patch = {}
    for key,words in {"city":["北京","杭州","上海"],"time":["今晚","明晚"]}.items():
        for word in words:
            if word in text:
                patch[key] = word
    return intent,patch
def update_state(uid,event):
    intent,patch = event
    if intent=="cancel":
        states.pop(uid,None)
        return {}
    s = states.get(uid,{})
    if intent and intent!=s.get("task"):
        s = {"task":intent}
    if s:
        states[uid] = {**s,**patch}
    return states.get(uid,{})
def generate(s):
    if not s:
        return "当前无待办"
    for field in ["city","time"]:
        if field not in s:
            return "请补充"+field
    return "待确认："+s["task"]+" "+s["city"]+s["time"]
for uid,text in [("A","订餐，北京今晚"),("B","上海天气"),("A","改成杭州"),
                 ("A","改成明晚"),("A","取消")]:
    s = update_state(uid,parse(text))
    print(uid,generate(s))
    if text=="改成杭州":
        assert s["time"]=="今晚"
assert "A" not in states and states["B"]=={"task":"weather","city":"上海"}
```

**核对结果**　A 在修改城市后仍为今晚，随后修改时间。取消清空 A，B 仍保留自己的城市。

这套小语法只处理单个肯定槽值。输入“别去杭州，改去北京”时循环会按词典顺序覆盖，可能选错。修复方式是抓取明确纠错后的短句，无法确定就追问。取消待确认草稿和撤回已提交订单也必须区分，后者需要订单号、授权和外部系统返回。

<a name="lab15"></a>

**实验 15　拦截歧义、否定与误确认**

对上一个解析器前置一层路由。只有明确匹配的单一地点才能写入。对闲聊和低置信度输入保持原状态。

```python
def route(text):
    if "不想订餐" in text or "取消" in text:
        return "核实取消",None
    target = text.split("改去")[-1]
    cities = set(re.findall("北京|杭州|上海",target))
    if len(cities)==1:
        return "候选城市",cities.pop()
    if text=="讲个笑话":
        return "闲聊",None
    return "澄清",None
print([route(s) for s in ["杭州还是北京","别去杭州，改去北京","不想订餐","讲个笑话"]])
assert route("别去杭州，改去北京")[1]=="北京" and route("杭州还是北京")[1] is None
```

**核对结果**　双地点要求澄清，明确改口取更正内容，否定不会创建任务。外部动作仍需另行授权。

开放域聊天可接独立的生成器，不给它订单写入权限。评测时用意图准确率、槽位 F1、完整状态准确率和最终任务成功率分层定位。城市和时间各对一半，可能没有任何一轮同时填对，两项槽位分数不足以代表完整对话质量。

<a name="ch21"></a>

## 21　协同过滤、内容推荐与混合排序

**[阅读讲义　协同过滤、内容推荐与混合排序](lessons/21.md)**

### 21.1　从共现计数推到矩阵

把用户看过的物品列表倒过来，得到每部电影的用户集合 $U_i$。二值交互矩阵 $X$ 每行是用户，每列是电影。$X^\top X$ 的对角线是观看人数，非对角线是共同用户数。

$$
s_{ij}=\frac{|U_i\cap U_j|}{\sqrt{|U_i||U_j|}},\qquad
r^{CF}_{uj}=\sum_{i\in H_u} w_{ui}s_{ij}.
$$

令 $w_{ui}$ 为评分。共现关系仍用二值矩阵计算，重复观看不重复计人。无观看者的电影记相似度 0。热门电影的分母较大，能削弱一部分热门偏差。只靠一名共同用户也可能得到 1 分，生产中可乘 $n_{ij}/(n_{ij}+\lambda)$ 抑制低支持度。

<a name="lab16"></a>

**实验 16　用集合核对矩阵的一格**

只用第 5 天之前的事件。A 的观众是 u1 和 u2，C 的观众是 u2 和 u3。用倒排索引核对贡献。

```python
train,_ = history()
users = train.groupby("item").user.agg(set)
a,c = users["A"],users["C"]
sim = len(a&c)/math.sqrt(len(a)*len(c))
print(sorted(a&c),sim,signals(train,"u1"))
assert sim==.5 and signals(train,"u1").loc["G","cf"]==0
```

**核对结果**　共同用户仅 u2，相似度 0.5。u1 重看 A 不会把共同人数翻倍。

### 21.2　内容画像和融合

把类型、导演、演员等类别按字段加前缀做独热编码，防止同名字符串混用。本例只保留类型和导演，先把每行向量归一化，再按评分加权平均：

$$
p_u=\frac{\sum_{i\in H_u}w_{ui}f_i}{\sum_{i\in H_u}w_{ui}},\qquad
r^{CB}_{uj}=\cos(p_u,f_j).
$$

若评分有负值，要先定义“讨厌”和“没看过”各自的编码。本例所有评分都当作正向强度。用历史偏好向量与目录中每一项比较，G 虽无交互，也能从与 A 同类型、同导演得到内容分。

每一路仅在正候选内做 min-max 归一化。分数全相同按作业设为 1，没有候选则为 0。最后 $R=\alpha\hat r^{CF}+(1-\alpha)\hat r^{CB}$。实际候选资格由归一化前的非零信号决定，因为最小的有效候选也会缩到 0。相同融合分按电影目录顺序稳定排序。

<a name="lab17"></a>

**实验 17　给 u1 的推荐附上可验证的理由**

查看两路原始分和融合排名。模拟纯内容、混合、纯协同。检查未看项和新用户处理。

```python
tr,_ = history()
scores = signals(tr,"u1")
grid = pd.DataFrame({a:recommend(tr,"u1",a,7) for a in [0,.3,.6,1]}).fillna(0)
print(scores.round(3),grid.round(3))
assert recommend(tr,"new").empty and not (set(grid.index)&{"A","B"})
assert "G" in recommend(tr,"u1",0,7) and "G" not in recommend(tr,"u1",1,7)
ax = grid.T.plot(figsize=(6,3),style=["o-","x--","s-"],markersize=7,
                 color=["#087665","#ce6936","#335887"])
ax.set_title("C and E have identical scores",fontsize=10)
plt.xlabel("Collaborative weight")
plt.ylabel("Combined score")
plt.tight_layout()
plt.show()
```

![调整协同权重后候选的融合分](images/lab17.png)

*图 3　调整协同权重后候选的融合分*

**核对结果**　G 在纯协同中没有依据，在内容路线有依据。新用户沿用作业的空列表约定。

**用 u1 的两次有效观看手算一次。** C 与 A 的共同观众是 u2，与 B 的共同观众是 u3。A、B、C 各有 2、3、2 名观众，故 C 的协同分为 $5/2+4/\sqrt{6}\approx4.133$。E 恰好获得相同分。两条协同分都归一化为 1。内容分方面，C、E 约为 0.703，G 约为 0.781，归一化后分别为 0、0、1。这样 C 和 E 的融合分都为 $\alpha$，G 为 $1-\alpha$。图中 C 和 E 重合，在 0.5 处与 G 相交。若 Top-2 中只能给同分者留一个位置，目录顺序会影响结果。

图里未入选的候选也填成 0 以便作图。排查时必须查看原始集合，区分“根本没召回”和“归一化后恰好为零”。给出理由时可以引用“与 A 同导演”或“与 B 有共同观众”，不要臆测用户的个人属性。

### 21.3　按时间留出下一次行为

逐用户留出末次观看有一个隐患。若全局时间不一致，其他用户未来的行为可能已经进入了邻居统计。这里取统一时点，第 5 天前训练，之后每人首条事件作目标。所有目标用户都进分母，包括没有历史的 u6。每次比较都从训练段重建画像。

<a name="lab18"></a>

**实验 18　对照命中、覆盖与多样性**

命中看目标是否在前两条，覆盖率用推荐过的不同影片数除以目录大小，多样性统计两条推荐类型不同的列表占比。

```python
tr,te = history()
catalog = table("movies").set_index("id")
assert tr.day.max()<te.day.min()
for a in [0,.6,1]:
    seen,hit,div,empty = set(),[],[],0
    for r in te.itertuples():
        ids = recommend(tr,r.user,a,2).index.tolist()
        seen.update(ids)
        hit.append(r.item in ids)
        empty += int(not ids)
        if len(ids)==2:
            div.append(catalog.loc[ids,"genre"].nunique()==2)
    print(a,"命中",sum(hit),"/",len(hit),"覆盖",len(seen),"/",len(catalog),
          "不同类型",sum(div),"/",len(div),"空列表",empty)
```

**核对结果**　空列表记为未命中。多样性只统计凑齐两条的用户，同时报告可统计人数，不能把缺失当成零。

| 协同权重 | 命中用户 | 覆盖影片 | 两部不同类型 / 凑齐两部 | 空列表 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 5/6 | 6/7 | 2/4 | 1 |
| 0.6 | 5/6 | 6/7 | 3/4 | 1 |
| 1 | 3/6 | 4/7 | 2/3 | 2 |

u4 只看过 D，没有其他共现物品，纯协同给不出候选。目录中 F 与 D 都是纪录片，所以内容分能找回它。u6 没有训练期历史，三组都返回空。业务如果只看已获得两条推荐的用户，会从分母里排掉最难服务的群体。建议把返回率、足量率和条件多样性一起报告。

$Hit@K=|U|^{-1}\sum_u [y_u\in L_u^K]$。只留一个正例时它等于逐用户 Recall@K。留多个正例时命中任一个就可让 Hit 取 1，召回率仍可能很低。产品若要求给新用户推荐热门电影，应另建带兜底的实验组，明确热门榜的统计截止日，分别报告冷用户和老用户。

---

<a name="review"></a>

## 复做与验收

| 挑战 | 操作 | 验收 |
| --- | --- | --- |
| 重试 | 同一编号改坐标，换房间再试 | 前者冲突，后者独立，状态可核查 |
| 附件 | 将有效表放到第二个工作表，再删 PRICE 列 | 有效时读取 8 行，失败时明确缺列 |
| 对话 | 两个用户交错纠错再取消 | 无串话，不会声称已下单 |
| 推荐 | 换训练截止日，观察 G 与新用户 | 保留训练期人数、未推荐人数及每个用户的候选理由 |

**答辩**　让同学随机选择一个“成功”的响应。找出它的独立证明，例如落子后的版本号、附件字节、可定位的表格行或外部确认号。只有自然语言描述时，把状态退回待核实。

[回到实验导航](#labs) · [返回课程目录](../README.md) · [下一篇　模型优化、推理一致性与服务部署](../part-07/README.md)
