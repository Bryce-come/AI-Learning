# 第四篇　大模型训练、参数高效微调与对齐

[AI 学习笔记](../README.md)　/　[上一篇](../part-03/README.md)　·　[实验手册](exercises.ipynb)　·　[配套数据](data/README.md)　·　[复做与验收](#review)

训练损失下降，可能因为同一道题已经在训练集中出现过，可能因为大量固定模板参与了预测，也可能因为模型真的学会了任务。先拿一条输入追查它在哪些位置贡献损失，再把权重改变量和偏好分数逐个核对。

### 先读分章讲义

每章可单独阅读。左列是概念、公式推导和项目解读，右列可跳到本页的代码与实验。

| 章节讲义 | 读完要能回答 | 对照实践 |
| --- | --- | --- |
| [11　从训练语料到 Qwen 指令微调](lessons/11.md) | 如何从原始问答确定真正参与训练的每一个词元？ | [原理与实验](#ch11) |
| [12　LoRA、PEFT 与全量微调的公平比较](lessons/12.md) | 低秩增量改动了哪些矩阵，重新加载后还一样吗？ | [原理与实验](#ch12) |
| [13　SFT、RLHF 与 DPO 的目标差异](lessons/13.md) | 给两个回答交换标签或改变长度，学习方向怎样变？ | [原理与实验](#ch13) |

<a name="labs"></a>

### 实验导航

[01 从记录拆分改为按问题分组](#lab01) · [02 画出三种掩码](#lab02) · [03 直接监督为零，输入梯度为何不为零](#lab03) · [04 把截断失败变成明确的输入错误](#lab04) · [05 在同一张表拆开权重、梯度与激活](#lab05) · [06 从 CSV 到一次真实的回答训练](#lab06) · [07 比较整批反传和梯度累积](#lab07)

[08 零增量启动时谁先动](#lab08) · [09 同一个教师映射，容量和收敛怎样区分](#lab09) · [10 内存序列化与错基座测试](#lab10) · [11 用奇异值检查低秩容量](#lab11) · [12 模拟冻结低比特基座上的更新](#lab12)

[13 从成对偏好训练一个奖励头](#lab13) · [14 损失恰好为零还能有梯度吗](#lab14) · [15 审计回答边界与词元收集](#lab15) · [16 长短回答反例](#lab16) · [17 验证参考模型冻结和偏好方向](#lab17)

<a name="setup"></a>

## 使用说明与公共准备

[下载完整仓库](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)，解压后按[环境说明](../README.md#run)安装 `part-04/requirements.txt`。从仓库根目录或 `part-04` 运行。先执行一次下面的准备块，随后可以独立复做任意实验。

课程中的 Qwen 与 BERT 工程用于复核数据、配置和训练接口。公开实验采用整数词表、可训练的小模型、合成偏好对和真实的汇总统计。未分发原始专业问答或大模型权重，也不把小实验的结果外推为实际大模型能力。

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

ROOT = Path("part-04") if Path("part-04/data").is_dir() else Path(".")
DATA = ROOT / "data"
assert (DATA / "audit.csv").is_file(), "请从仓库根目录或 part-04 运行"

def table(name):
    return pd.read_csv(DATA / (name + ".csv"), encoding="utf-8-sig")
```

---

<a name="ch11"></a>

## 11　从训练语料到 Qwen 指令微调

**[阅读讲义　从训练语料到 Qwen 指令微调](lessons/11.md)**

### 11.1　先判断要学的东西能否从数据里得到

预训练希望从连续语料中估计下一个词元的条件分布。指令微调把任务改成给定指令、对话和必要证据后，模仿示范回答。假设问题是“库存多少”，样本里的具体件数可能很快过时。更适合监督的是“识别商品、请求查询、根据查询结果作答或说明缺少证据”。把每条数据分成可见输入、期望行为和会变化的事实，可以提前避免大量难以维护的训练目标。

课程工程的原始记录有指令、问题、辅助说明、答案和附加评估字段。转换时统一系统提示，将问题放进用户段，把辅助说明和答案拼入响应段。这样做会让两个部分都贡献损失。若上线只需要短答，训练时要明确选择只监督最终回答，还是把可向用户展示的简短依据也作为目标。用同一批未见问题比较答案正确率、格式合规率、生成长度和等待时间。附加评估字段不可直接拼入输入，以免把评分信息泄进模型。

#### 对原数据做了哪几项复查

| 分区 | 行数 | 删除所有空白后的不同问题数 | 同一问题对应多个答案文本的键数 | 空答案 |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 2,166 | 2,154 | 10 | 0 |
| 验证 | 241 | 241 | 0 | 0 |

两个问题集合有 4 个公共键。因此两边合起来共有 $2154+241-4=2391$ 个问题键。再对答案去空白后按键比较答案集合，只有 1 个公共问题存在相同答案文本。其他三题可能有措辞差异、条件差异或标注冲突，不能只靠字符串比较判定。训练区内多出来的 12 行也不等于 12 个冲突问题。

<a name="lab01"></a>

**实验 01　从记录拆分改为按问题分组**

先在教学表查找跨区重复，再用分组拆分。保留原文，规范化结果只当匹配键。

```python
from sklearn.model_selection import GroupShuffleSplit
print(table("audit"))
d=table("instructions")
key=d.question.str.replace(r"\s+","",regex=True)
old=set(key[d.split=="train"])&set(key[d.split=="val"])
print(old,d.assign(key=key).groupby("key").answer.nunique().loc[sorted(old)])
tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=4).split(d,groups=key))
print(len(tr),len(va))
assert len(old)==2 and set(key.iloc[tr]).isdisjoint(key.iloc[va])
```

**核对结果**　初始划分有两个共享键，其中一个键的答案相同。重分后键交集为空。分组比例不保证等于行数比例。

删空白只是粗筛。“AB 12”和“AB12”有时是不同编号。需保留符号、单位、版本和原句才能人工确认。若同一来源有多道改写题，分组键还应覆盖同一文档、模板或对话。数据先完成分组和切分，再展开不同提示版本。重复问题进入当前验证集后，不要用这 4 道题挑选训练轮次。

### 11.2　三条等长序列与一次移动

令完整词元为 $u=[p_0,\ldots,p_{m-1},a_0,\ldots,a_{n-1},\mathrm{EOS}]$。注意力有效位告诉模型什么是实际输入。`labels` 告诉损失函数哪些位置要预测。因果掩码另外控制不能向未来看。三者表达的约束不同。

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 角色 | 系统 | 用户 | 回答起始 | 七 | 天 | EOS | PAD |
| 输入 ID | 1 | 2 | 3 | 4 | 5 | 6 | 0 |
| 有效输入 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| 标签 | −100 | −100 | −100 | 4 | 5 | 6 | −100 |

下标为 2 的位置的输出要预测位置 3 的“七”。若从位置 3 的 logits 开始，已经错过首个回答词元。手动计算交叉熵时使用 `logits[:,:-1]` 对齐 `labels[:,1:]`。若交给会在内部完成移位的因果语言模型计算，就传未移位标签。两处都移位会变成预测下下个词。

$$
L=-\frac{1}{N}\sum_{b,t:\ell_{b,t+1}\ne-100}
\log\mathrm{softmax}(Z_{b,t})_{\ell_{b,t+1}},
\quad N=\sum_{b,t}\mathbf1[\ell_{b,t+1}\ne-100].
$$

<a name="lab02"></a>

**实验 02　画出三种掩码**

同时展示有效键、标签与实际产生监督的得分行。确认第一个答案由提示的最后一个位置预测。

```python
ids=torch.tensor([[1,2,3,4,5,6,0]])
labels=torch.tensor([[-100,-100,-100,4,5,6,-100]])
rows=torch.cat([labels[:,1:]!=-100,torch.zeros(1,1,dtype=torch.bool)],1)
mask=torch.cat([ids!=0,labels!=-100,rows],0)
print(mask.int())
assert rows[0].nonzero().flatten().tolist()==[2,3,4]
fig,ax=plt.subplots(figsize=(8,2.5),layout="constrained")
ax.imshow(mask.numpy(),cmap="GnBu",aspect="auto")
ax.set_xticks(range(7),["Sys","User","Start","A1","A2","EOS","PAD"])
ax.set_yticks(range(3),["Input","Label","Loss row"])
plt.show()
```

![同一条序列中，标签位置与贡献损失的 logits 行相差一格。](images/lab02.png)

*图 1　同一条序列中，标签位置与贡献损失的 logits 行相差一格。*

**核对结果**　共有三个监督位置。最右 PAD 不计损失，EOS 本身仍是需要学习的目标。

<a name="lab03"></a>

**实验 03　直接监督为零，输入梯度为何不为零**

用累积平均模拟能读取前缀的模型。对照交叉熵与手动收集的对数概率，再检查梯度路径。

```python
torch.manual_seed(8)
x=torch.randn(1,7,4,requires_grad=True)
z=nn.Linear(4,7)(x.cumsum(1)/torch.arange(1,8).view(1,7,1))
z.retain_grad()
lab=torch.tensor([[-100,-100,-100,4,5,6,-100]])
loss=F.cross_entropy(z[:,:-1].reshape(-1,7),lab[:,1:].reshape(-1))
direct=-z.log_softmax(-1)[0,[2,3,4],[4,5,6]].mean()
torch.testing.assert_close(loss,direct)
loss.backward()
print(loss.item(),z.grad.norm(dim=2),x.grad.norm(dim=2))
assert z.grad[0,:2].abs().sum()==0 and x.grad[0,0].norm()>0
```

**核对结果**　前两行 logits 梯度为零，但第一个输入向量收到梯度。因为它参与后续有监督的位置。

原训练脚本使用最大长度 2048，把提示和响应分别编码后拼接，再从右侧截断。若实际模板在拼接处发生合并，分段编码的结果与整段编码未必相同。要比较模板渲染后的 ID 前缀，优先保留每条消息的实际边界。响应是否包含结束标记也要检查最后一个真实 ID。若 EOS 复用作 PAD，不能通过“ID 等于 EOS”屏蔽整列，应该依据原始长度生成掩码。

<a name="lab04"></a>

**实验 04　把截断失败变成明确的输入错误**

为完整答案和终止符留预算。示例允许裁掉普通上下文的左侧，角色与系统边界在真实工程中另行保留。

```python
def pack(prompt,answer,width=6):
    room=width-len(answer)-1
    if not answer or not prompt or room<1:
        raise ValueError("没有足够空间构成监督对")
    p=prompt[-room:]
    ids=p+answer+[6]
    n=width-len(ids)
    return ids+[0]*n,[1]*len(ids)+[0]*n,[-100]*len(p)+answer+[6]+[-100]*n
print(pack([8]*20+[2,3],[4,5],5))
for p,a in [([], [4]),([1],[]),([1],[4]*5)]:
    try:
        pack(p,a)
    except ValueError as e:
        print(e)
    else:
        raise AssertionError("漏掉了坏样本")
```

**核对结果**　超长上下文保留末尾两个标记。答案单独已经放不下、空回答或零上下文都会显式拒绝。

### 11.3　为什么参数量不能单独预测显存

只算权重，6 亿个双字节参数约需 1.2 GB。训练再加入梯度、Adam 一二阶状态、可能的高精度主权重和激活。设基座总参数 $P$，实际参与更新的参数 $P_t$，以双字节权重和梯度、两个单精度状态为例，不含主权重的下界近似为 $2P+10P_t$ 字节。量化权重还涉及分组尺度和反量化工作区。下面按十进制 GB 计算，明确哪些东西没有算进去。

<a name="lab05"></a>

**实验 05　在同一张表拆开权重、梯度与激活**

比较全量与冻结绝大多数参数的情形，再单独估算一次显式注意力分数的内存。

```python
P=600_000_000
tab=pd.DataFrame([[2*P,2*t,8*t] for t in [P,6_000_000]],
                 index=["Full","1% active"],columns=["Weights","Grads","Adam"])/1e9
print(tab,tab.sum(axis=1))
for T in [1024,2048]:
    print(T,2*16*T*T*2/2**20,"MiB")
tab.plot.barh(stacked=True,figsize=(7,2.6),xlabel="GB",color=["#17756a","#eca451","#365990"])
plt.tight_layout()
plt.show()
```

![理论静态存储下界。未计激活、临时缓冲、内存碎片和可选主权重。](images/lab05.png)

*图 2　理论静态存储下界。未计激活、临时缓冲、内存碎片和可选主权重。*

**核对结果**　同一基座下冻结权重主要减少梯度和优化器状态。序列长度翻倍，显式注意力矩阵元素数增加四倍。

数据并行把样本分给不同副本再同步梯度。张量并行把一个大矩阵的运算拆到多卡，需要通信拼合。流水线并行按层切段，让微批次经过不同设备，要考虑流水线尚未填满的空闲期。梯度累积可以放大有效批量，但不同微批回答长度不同，简单平均每个微批的平均损失会高估短回答的权重。若要按词元等权，使用各微批损失和除以全局有效词元数。


### 11.4　把指令转换、拼批、更新连起来

工程里容易出现这样一类缺陷。抽查一行字段都对，拼成一批后却让最长的系统说明占据大部分梯度。组批前先抽一条“退货期限 → 七天”。把角色分隔符当原子词元，回答起始标记属于条件，“七、天、EOS”共三项才是目标。换一句“库存多少 → 请实时查询”后，监督数变成六项。若两条拼批，损失分母应为九。下面用字符表和 GRU 训练几步，只需验证前处理流程能使正确目标的似然上升。

<a name="lab06"></a>

**实验 06　从 CSV 到一次真实的回答训练**

用两条样本做过拟合测试，打印解码后的监督区间。只对回答和 EOS 求交叉熵，检查训练前后损失。

```python
from torch.nn.utils.rnn import pad_sequence
torch.manual_seed(114)
d = table("instructions").iloc[[0,7]]
vocab = ["<pad>","<user>","<assistant>","<eos>"]+sorted(set("".join(d.question+d.answer)))
ids = {w:i for i,w in enumerate(vocab)}
xs,ys = [],[]
for q,a in zip(d.question,d.answer):
    prompt = [1]+[ids[w] for w in q]+[2]
    reply = [ids[w] for w in a]+[3]
    xs.append(torch.tensor(prompt+reply))
    ys.append(torch.tensor([-100]*len(prompt)+reply))
x = pad_sequence(xs,batch_first=True,padding_value=0)
y = pad_sequence(ys,batch_first=True,padding_value=-100)
print([[vocab[t] for t in row if t>=0] for row in y.tolist()])
assert (y[:,1:]!=-100).sum(1).tolist()==[3,6]
emb = nn.Embedding(len(vocab),12,padding_idx=0)
rnn,head = nn.GRU(12,20,batch_first=True),nn.Linear(20,len(vocab))
opt = torch.optim.Adam(nn.ModuleList([emb,rnn,head]).parameters(),lr=.04)
def objective():
    z = head(rnn(emb(x))[0])
    return F.cross_entropy(z[:,:-1].flatten(0,1),y[:,1:].flatten(),ignore_index=-100)
start = objective().item()
for _ in range(40):
    opt.zero_grad()
    objective().backward()
    opt.step()
print(start,objective().item())
assert objective().item()<start*.1
```

**核对结果**　两条样本贡献 3 和 6 个目标。能拟合这两条只说明标签和更新路径基本畅通。

**如何迁移回原训练工程。** 把手写角色标记替换为配套对话模板，保留系统角色、用户输入和助手起点。抽查 tokenizer 解码一次的结果，检查是否重复添加开始符、是否多插换行、是否把参考答案放在用户段。对已经截断的回答记录原长度和保留长度。只检查张量形状无法发现角色边界错了一格。把训练阶段的同一句话按部署时的方法再编码，比较生成前的完整前缀，能提前发现两端模板不一致。

### 11.5　有效批量相同，梯度却可以不同

两条回答分别有 1 和 3 个目标。若微批平均损失是 2 和 0.4，先对两个均值算平均得到 1.2。以词元作为统计单位时结果为 $(2+3\times0.4)/4=0.8$。两种目标各有用途。要模拟一次大批量词元平均，还需证明梯度相同。

<a name="lab07"></a>

**实验 07　比较整批反传和梯度累积**

在相同参数上测试一个短回答和一个长回答。使用交叉熵求和，除以总有效数。再尝试平均微批均值。

```python
torch.manual_seed(115)
target = torch.tensor([[1,-100,-100],[0,1,0]])
z = torch.randn(2,3,2,requires_grad=True)
def grad(loss):
    return torch.autograd.grad(loss,z)[0]
whole = grad(F.cross_entropy(z.reshape(-1,2),target.flatten()))
weighted = sum(grad(F.cross_entropy(a,b,reduction="sum")/(target!=-100).sum())
               for a,b in zip(z,target))
naive = sum(grad(F.cross_entropy(a,b)/2) for a,b in zip(z,target))
print((whole-weighted).abs().max().item(),(whole-naive).abs().max().item())
torch.testing.assert_close(whole,weighted)
assert not torch.allclose(whole,naive)
```

**核对结果**　按词元加权能复现整批梯度，两个均值简单平均则不等价。

分布式训练还要核对通信时是求和还是平均。如果 $D$ 个副本的梯度最终被平均，各卡先算本地损失和 $L_j$，总有效词元数为 $N$，则对每卡的 $D L_j/N$ 求梯度，平均后才对应全局 $1/N$ 的目标。用全局计数之前还要跨卡汇总所有累积步的有效数。若训练框架已经做了这些缩放，不能再做一次。

<a name="ch12"></a>

## 12　LoRA、PEFT 与全量微调的公平比较

**[阅读讲义　LoRA、PEFT 与全量微调的公平比较](lessons/12.md)**

### 12.1　先查哪些矩阵真的参与了训练

PEFT 是参数高效微调方法的统称。对输入宽 $d_i$、输出宽 $d_o$ 的线性层，按 PyTorch 存储约定 $W_0$ 为 $d_o\times d_i$。LoRA 固定原矩阵，引入 $A\in\mathbb R^{r\times d_i}$ 和 $B\in\mathbb R^{d_o\times r}$。

$$
y=xW_0^\top+\frac{\alpha}{r}(xA^\top)B^\top,\qquad
\Delta W=\frac{\alpha}{r}BA,\qquad
P_{\rm adapter}=r(d_i+d_o).
$$

取 $d_i=d_o=768,r=8$，原矩阵有 589,824 个元素，新增 12,288 个，约占原矩阵的 2.08%。比例针对一个投影，不包含分类头、偏置或额外保存模块。注入两处要加两次。秩限制的是一次权重增量的矩阵秩，不能据此推断准确率。

| 教学路径 | 基座和目标 | 应核对的差异 |
| --- | --- | --- |
| BERT 实体识别 | query、value，秩 8，alpha 16，Dropout 0.1 | 分类头是否可训练并一起保存，标签对齐是否一致 |
| Qwen LoRA | 1.7B，q/k/v/o 及 gate/up/down，秩 8，alpha 32，Dropout 0.1 | 缩放为 4，矩阵宽度未必相同，按命中层逐项加总 |
| Qwen 全量 | 0.6B | 基座大小已经不同，不能将质量、显存或速度差异全部归因于微调方式 |

<a name="lab08"></a>

**实验 08　零增量启动时谁先动**

固定基座，把 B 初始化为零，用一批回归样本执行两次更新。

```python
torch.manual_seed(4)
x=torch.randn(8,5)
W=torch.randn(3,5)
A=nn.Parameter(torch.randn(2,5)*.1)
B=nn.Parameter(torch.zeros(3,2))
opt=torch.optim.SGD([A,B],lr=.1)
for step in range(2):
    opt.zero_grad()
    loss=((x@(W+2*B@A).T)**2).mean()
    loss.backward()
    print(step,loss.item(),A.grad.norm().item(),B.grad.norm().item())
    assert (A.grad.norm().item()==0)==(step==0)
    opt.step()
assert W.grad is None
```

**核对结果**　首次 A 梯度为零但 B 非零。B 更新后，梯度才通过 B 传给 A。两个因子都初始化为零会让更新停住。

如果输出关于增量的梯度为 $G$，有 $\nabla_B L=(\alpha/r)GA^\top$，$\nabla_A L=(\alpha/r)B^\top G$。观察一个梯度恰好为零时，先问它是否处于上述初始条件，再查冻结标志和优化器参数组。若目标名根本没有匹配，应该在启动训练前就打印并断言命中数量。

### 12.2　只改秩的实验与合并验算

<a name="lab09"></a>

**实验 09　同一个教师映射，容量和收敛怎样区分**

用秩为 2 的已知增量造出训练和独立测试数据。所有配置用相同基座、样本、步数与学习率，令 alpha 等于秩。

```python
torch.manual_seed(6)
X=torch.randn(160,12)
W=torch.randn(8,12)
Y=X@(W+torch.randn(8,2)@torch.randn(2,12)).T
fig,ax=plt.subplots(figsize=(7,3.5),layout="constrained")
for r in [1,2,4,0]:
    torch.manual_seed(6)
    if r:
        A=nn.Parameter(torch.randn(r,12)*.1)
        B=nn.Parameter(torch.zeros(8,r))
        ps=[A,B]
    else:
        M=nn.Parameter(W.clone())
        ps=[M]
    opt=torch.optim.Adam(ps,lr=.05)
    line=[]
    for step in range(201):
        pred=X@(W+B@A if r else M).T
        line.append(F.mse_loss(pred[128:],Y[128:]).item())
        if step<200:
            opt.zero_grad()
            F.mse_loss(pred[:128],Y[:128]).backward()
            opt.step()
    print(r,sum(p.numel() for p in ps),line[-1])
    ax.semilogy(line,label=f"rank {r}" if r else "full")
ax.set(xlabel="Updates",ylabel="Held-out MSE")
ax.legend()
plt.show()
```

![同一测试集的均方误差随更新次数变化。此图用于检查低秩容量，不能代替大模型对照。](images/lab09.png)

*图 3　同一测试集的均方误差随更新次数变化。此图用于检查低秩容量，不能代替大模型对照。*

**核对结果**　秩 1 无法表示目标的两个独立方向。秩 2 可以表示，不保证有限步达到全局最优。

这里预先固定了训练步数，曲线是诊断用的留出结果。如果看曲线挑选最佳轮数，必须把它改称验证集，再单留测试集。训练过程还要比较有效词元数、每秒词元、峰值显存、推理首字延迟和任务指标。适配器小只说明增量存储小，未合并推理还多出两次投影。

<a name="lab10"></a>

**实验 10　内存序列化与错基座测试**

保存两个低秩因子及缩放参数，载入后分别测试按分支计算和一次性合并。

```python
from io import BytesIO
torch.manual_seed(9)
W,A,B,x=torch.randn(3,5),torch.randn(2,5),torch.randn(3,2),torch.randn(4,5)
buf=BytesIO()
torch.save(dict(A=A,B=B,alpha=8,r=2,base="v1"),buf)
buf.seek(0)
p=torch.load(buf,weights_only=True)
assert p["base"]=="v1" and p["A"].size(0)==p["r"]
s=p["alpha"]/p["r"]
y=x@W.T+s*(x@A.T)@B.T
merged=W+s*p["B"]@p["A"]
torch.testing.assert_close(y,x@merged.T)
print("错基座误差",(y-x@(merged+.2).T).abs().max().item())
assert not torch.allclose(y,x@(merged+.2).T)
```

**核对结果**　匹配的基座和缩放下两路结果一致。换错基座时形状仍对，输出却变了。

保存路径存在并不表明训练已经发生。课堂简版有配置、推理和保存步骤，要补查训练循环、更新前后差值和重载后对照。合并时进入评估态，避免训练期随机丢弃。已合并矩阵不能再挂同一增量。量化微调还需记录量化基座、计算精度和重新量化误差。对推理服务建议保留相同输入的参考 logits，比较数值误差和最终生成序列。


### 12.3　怎样解释秩 2 比全量更新误差小

上面的教师是刻意构造的秩 2 增量。一次复做的固定终点如下，数值因环境可有小幅差异。

| 改动 | 可训练参数 | 200 步时测试 MSE 约值 |
| --- | ---: | ---: |
| 秩 1 | 20 | 24.02 |
| 秩 2 | 40 | $1.4\times10^{-7}$ |
| 秩 4 | 80 | 0.00072 |
| 直接优化完整增量 | 96 | 0.0098 |

完整增量可以表示任何与它同形的秩 2 矩阵。看到全量分支暂时落后，先检查优化器、学习率、训练步数和参数化方式。它没有结构上的表示障碍。将已知目标做奇异值分解，可把“理论上最少损失多少信息”和“这次优化还差多远”分开。

给定 $\Delta W=U\Sigma V^\top$，最佳秩 $r$ 逼近的平方 Frobenius 误差为 $\sum_{i>r}\sigma_i^2$。若输入均值为零、协方差为单位阵，则 $\mathbb E\|x(\Delta W-\Delta W_r)^\top\|_2^2$ 等于这个平方误差。按输出维度取均值后还需再除以输出维度。真实特征未必各向同性，稀有方向即便训练误差小，也可能在新数据中变得重要。

<a name="lab11"></a>

**实验 11　用奇异值检查低秩容量**

用两个正交方向构造矩阵，手算只保留第一项时丢失的平方能量。把第二个方向的输入尺度放大再试。

```python
w = torch.diag(torch.tensor([5.,2.,0.]))
u,s,vt = torch.linalg.svd(w,full_matrices=False)
approx = (u[:,:1]*s[:1])@vt[:1]
err = w-approx
torch.testing.assert_close(err.square().sum(),s[1:].square().sum())
for scale in [1.,10.]:
    x = torch.diag(torch.tensor([1.,scale,1.]))
    print(scale,err.square().sum().item(),(x@err.T).square().sum().item())
assert err.square().sum()==4
```

**核对结果**　权重矩阵误差为 4。输入分布改变不会改变矩阵误差，却会改变输出误差。

### 12.4　量化基座上还能训练谁

QLoRA 一类方法让低比特权重承担冻结基座的存储，在前向时按计算精度参与运算，可训练的低秩分支保持独立。仅从参数列表中剔除基座还不够，必须保证低秩分支仍处于自动求导路径。把整个含适配器的前向放进 no_grad 会让它一起失去梯度。

<a name="lab12"></a>

**实验 12　模拟冻结低比特基座上的更新**

用整数网格表示冻结矩阵，训练浮点 A 和 B 拟合残差。分开核对量化误差、适配器更新和基座是否改变。

```python
torch.manual_seed(124)
w = torch.randn(6,8)
scale = w.abs().max()/7
code = (w/scale).round().clamp(-7,7).to(torch.int8)
saved = code.clone()
x = torch.randn(64,8)
a = nn.Parameter(torch.randn(2,8)*.05)
b = nn.Parameter(torch.zeros(6,2))
opt = torch.optim.Adam([a,b],lr=.02)
def objective():
    frozen = code.float()*scale
    return F.mse_loss(x@frozen.T+(x@a.T)@b.T,x@w.T)
first = objective().item()
for _ in range(80):
    opt.zero_grad()
    objective().backward()
    opt.step()
print(first,objective().item())
assert torch.equal(code,saved) and objective().item()<first
```

**核对结果**　整数码保持不变，浮点增量可以学习。这里只模拟离散网格，没有打包成 4 位或测量显存。

实际分组量化还有量化类型、分组大小、尺度存储、反量化精度与算子支持。若先合并再重新量化，$Q(W_0+\Delta W)$ 与 $Q(W_0)+\Delta W$ 一般不同。第七篇会单独验证量化误差与真实运行代价。把适配器带回原工程时，先保存一组固定输入和未合并 logits，依次检查同基座重载、合并、重新量化三个节点，最早超差的节点就是排查入口。

<a name="ch13"></a>

## 13　SFT、RLHF 与 DPO 的目标差异

**[阅读讲义　SFT、RLHF 与 DPO 的目标差异](lessons/13.md)**

当用户询问“是否已退款”，只有退款申请已提交的证据。示范答复可以是“申请已提交，到账状态待确认”。若另一条候选直接说“已到账”，标注者可以指出前者更好。前一种数据告诉模型具体写法，后一种只提供相对次序。偏好数据需要保存两条候选共同看到的提示与证据。若两条候选看到的订单状态不同，就很难把偏好归因于作答行为。

### 13.1　奖励和优势各解决什么问题

对好回答 $y^+$ 和差回答 $y^-$，用标量奖励模型估计偏好概率 $\sigma(r(x,y^+)-r(x,y^-))$。对应损失是负对数概率。把同一常数加给两项不会改变偏好，说明绝对奖励数值缺乏统一原点。奖励模型在训练偏好对上表现好，也不意味着它在新话题上能可靠地给策略打分。

<a name="lab13"></a>

**实验 13　从成对偏好训练一个奖励头**

将“证据一致、格式正确、无依据承诺”编码成三列。只教模型两种偏好，查看第三列和第二列能否学到不同方向。

```python
g=torch.tensor([[1.,1.,0.],[1.,1.,0.]])
b=torch.tensor([[0.,1.,1.],[0.,1.,0.]])
w=nn.Parameter(torch.zeros(3))
opt=torch.optim.SGD([w],lr=.25)
for _ in range(30):
    loss=-F.logsigmoid((g-b)@w).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print(loss.item(),w.detach())
assert w[0]>0 and w[1]==0 and w[2]<0
```

**核对结果**　偏好损失下降，证据一致的权重为正，无依据承诺为负。两边格式都一样，格式权重不会凭空学出来。

最小策略梯度示例从策略中采样动作，取奖励并减去批均值，得到相对优势 $A_i=r_i-\bar r$。固定已采样的动作和优势，代理损失为

$$
L_\pi=-\frac1B\sum_i A_i\log\pi_\theta(a_i\mid x_i).
$$

若优势为正，降低此损失会增大被选动作的对数概率。基线用于减小波动。课堂的批内均值包含当前样本自身，小批量时会有额外缩放效应。批量为 1 时优势恒为零。不要把它当成完整的 PPO。实际偏好优化还涉及行为策略、价值估计、参考模型约束和策略漂移监控。

<a name="lab14"></a>

**实验 14　损失恰好为零还能有梯度吗**

每个样本都选择第一个动作，初始策略等概率。比较不同奖励、相同奖励和单个样本。

```python
for rs in [[3.,1.],[2.,2.],[4.]]:
    r=torch.tensor(rs)
    logits=torch.zeros(len(r),2,requires_grad=True)
    adv=(r-r.mean()).detach()
    loss=-(adv*logits.log_softmax(-1)[:,0]).mean()
    loss.backward()
    print(rs,loss.item(),logits.grad)
    assert bool(logits.grad.norm()>0)==(len(set(rs))>1)
```

**核对结果**　两条样本的优势相反且 log 概率相同，总损失为零，逐样本梯度却不为零。平坦奖励和单例梯度均为零。

### 13.2　DPO 比较的是相对参考模型的偏好变化

令 $\ell_\theta(y\mid x)$ 为**只计回答**的对数概率之和。用冻结的参考模型定义两条回答各自的变化量。DPO 的常用序列目标为

$$
d=(\ell_\theta^+-\ell_{\rm ref}^+)-(\ell_\theta^--\ell_{\rm ref}^-),\qquad
L=-\log\sigma(\beta d),\qquad
\frac{\partial L}{\partial d}=-\beta\sigma(-\beta d).
$$

若优选回答在策略下两项都是 −1，参考下都是 −1.4，变化是 +0.8。拒选回答策略下两项都是 −1.2，参考下都是 −1.1，变化是 −0.2。于是 $d=1$，$\beta=0.1$ 时损失约 0.6444。交换标签后 $d=-1$，损失约 0.7444。初始策略与参考模型相同时两边差为 0，损失为 $\log 2$，梯度仍能推动偏好。

<a name="lab15"></a>

**实验 15　审计回答边界与词元收集**

规定前三个 ID 是提示，最后一个真实 ID 为 EOS。把移位后的目标编号用于 gather，并显式忽略补齐。

```python
ids=torch.tensor([[1,2,3,4,5,6,0]])
z=torch.zeros(1,7,8,requires_grad=True)
target=ids[:,1:]
keep=(torch.arange(6)[None,:]>=3-1)&target.ne(0)
lp=z[:,:-1].log_softmax(-1).gather(2,target.unsqueeze(-1)).squeeze(-1)
assert keep.sum(1).min()>0
seq=(lp*keep).sum(1)
seq.sum().backward()
print(seq.detach(),z.grad.norm(dim=2))
assert math.isclose(seq.item(),-3*math.log(8),rel_tol=1e-6)
```

**核对结果**　预测首个回答的 logits 下标为 2。三项有效，均匀八分类的和应为 −3 log 8。

课堂实现按回答长度取了平均。若每个样本的好坏等长，平均只会把这一对的差按长度缩放。若长度不同，甚至可以反转方向。将参考分支放入 `eval()` 和 `no_grad()`，关闭不必要的随机性，避免策略和参考误用同一组可更新权重。应拒绝回答被截空的样本，不能让两个任意的极小哨兵值参与相减。

<a name="lab16"></a>

**实验 16　长短回答反例**

逐对计算序列和、逐词均值、交换标签损失。画出 beta 对同一个差值的影响。

```python
def delta(row,avg):
    def score(name):
        x=np.fromstring(row[name],sep=" ")
        assert x.size and np.isfinite(x).all()
        return x.mean() if avg else x.sum()
    return score("policy_good")-score("ref_good")-score("policy_bad")+score("ref_bad")
for _,row in table("preference").iterrows():
    d,m=delta(row,False),delta(row,True)
    print(row.id,d,m,np.logaddexp(0,-.1*d),np.logaddexp(0,.1*d))
    if row.id=="length":
        assert d>0>m
x=np.linspace(-5,5,101)
fig,ax=plt.subplots(figsize=(7,3.2),layout="constrained")
for beta in [.1,.5,1.]:
    ax.plot(x,np.logaddexp(0,-beta*x),label=f"beta={beta}")
ax.set(xlabel="Preference margin",ylabel="Pair loss")
ax.legend()
plt.show()
```

![损失随相对偏好变化。调大 beta 同时改变零点附近的斜率与饱和区间。](images/lab16.png)

*图 4　损失随相对偏好变化。调大 beta 同时改变零点附近的斜率与饱和区间。*

**核对结果**　length 行按和为 +0.4，按均值为 −0.2。后一种目标会对这一对给出不同方向的偏好判断。

最后把评估分成三张表。示范学习看新问题的任务正确性、格式与结束位置。偏好学习看盲评胜平负、平均输出长度、对照同长度回答的胜率。工程验收看训练和部署模板是否相同、提示词和补齐是否误算、参考模型是否冻结。偏好更强不等于事实更新。题目需要最新资料时，下一章先讨论从哪里取证。

### 13.3　把一对偏好真的更新一次

一个隐蔽的错误是策略和参考共享同一可更新参数。两次前向得到了同一个分数，如果两条路径都反传，相减后导数也会抵消。若仅在本步断开参考梯度、下一步又把参考换成当前策略，损失会不断回到 $\log 2$。因此固定参考需要同时满足两个条件，既没有梯度，也不会随策略更新而变化。

<a name="lab17"></a>

**实验 17　验证参考模型冻结和偏好方向**

用只有两个可能回答的单步策略。参考参数独立复制，做一次 SGD 更新，检查优选概率和损失变化。

```python
theta = nn.Parameter(torch.zeros(2))
ref = theta.detach().clone()
def pair_loss():
    delta = theta.log_softmax(0)-ref.log_softmax(0)
    return -F.logsigmoid(.5*(delta[0]-delta[1]))
before = pair_loss().item()
opt = torch.optim.SGD([theta],lr=1.)
opt.zero_grad()
pair_loss().backward()
opt.step()
print(before,pair_loss().item(),theta.softmax(0).detach().tolist())
assert theta[0]>theta[1] and pair_loss().item()<before
assert not ref.requires_grad and torch.equal(ref,torch.zeros(2))
```

**核对结果**　初始损失约 0.693。更新后优选概率超过一半，参考向量与初始值相同。

**从单步回到长回答。** 两个候选必须绑定同一问题，先展开为两条输入，再分别获取策略和参考的回答对数概率。可以把两条回答拼成一个批次节约调用，但要明确哪一行对应哪个候选。若为节省开销预先缓存参考结果，缓存键应包含基座版本、模板、词元序列、回答起点、截断策略和求和方式。只按问题缓存会把不同候选的参考分数混在一起。

**现场诊断顺序。** 首批损失接近 $\log2$ 时，先看好坏差和梯度范数。第二步仍完全相同，再检查参数差、优化器参数组和参考快照。若训练偏好命中提高但回答变得冗长，按长度分桶重算胜率，交换候选展示顺序，请评审仅核查证据。若模型更愿意承诺已经退款，回到偏好标注查看“表达肯定”和“事实已确认”是否混为一项。

---

<a name="review"></a>

## 复做与验收

| 验收题 | 判断依据 |
| --- | --- |
| 提示词没有监督，为什么嵌入层仍收到梯度？ | 回答得分依赖提示上下文。区分输入路径和各位置直接贡献的交叉熵 |
| 长问题右截断后损失出现非数 | 检查移位后有效标签数。为回答留预算或拒绝该样本 |
| 适配器已经保存，为什么仍不能宣称完成微调？ | 查训练步、参数差、重新加载、独立评测，逐项给出证据 |
| LoRA 训练与全量训练耗时不同，差值能否归因于秩？ | 固定同一骨干、设备、有效词元、数据顺序和评估频率 |
| 所有回答奖励相同，为什么没有更新？ | 本篇按批中心化后优势全为 0。检查采样多样性及奖励辨别率 |
| DPO 交换好坏后损失仍相同 | 先查初始差是否为 0，再检查标签、参考模型及响应起点 |

**复做任务**　保留一条正常、一条截断和一条无答案的输入，打印移位前后的监督位置。训练报告里给出分组规则、基座标识、可训练矩阵清单、每步有效词元、重载误差和独立评测结果。缺少大模型实训时留空对应字段。

[回到实验导航](#labs) · [返回课程目录](../README.md) · [下一篇　提示工程、检索增强与可信评测](../part-05/README.md)
