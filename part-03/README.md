# 第三篇　序列建模、注意力与预训练语言模型

[AI 学习笔记](../README.md)　/　[上一篇](../part-02/README.md)　·　[实验手册](exercises.ipynb)　·　[配套数据](data/README.md)　·　[复做与验收](#review)

同一句“我的订单还没到”，情感模型可以读完整句子，生成模型在写“还”时不能偷看“没到”，客服系统还要判断用户是想查状态、问时效，还是申请退款。本篇用三种不同的可见范围，解释为什么相同的一串字会对应完全不同的训练与验收方法。

### 先读分章讲义

每章可单独阅读。左列是概念、公式推导和项目解读，右列可跳到本页的代码与实验。

| 章节讲义 | 读完要能回答 | 对照实践 |
| --- | --- | --- |
| [07　RNN、LSTM、GRU 与序列任务](lessons/07.md) | 生成和分类分别该取哪一步？双向模型何时会泄漏？ | [原理与实验](#ch07) |
| [08　手写多头注意力与 Transformer 编码器](lessons/08.md) | 怎样用张量形状、未来扰动和空行检查注意力？ | [原理与实验](#ch08) |
| [09　BERT 与 GPT 的训练目标和推理方式](lessons/09.md) | 同一句话拿来做填空和续写，标签如何移动？ | [原理与实验](#ch09) |
| [10　实体识别与 FAQ 智能问答](lessons/10.md) | 实体取对了，为什么还会答错问题？ | [原理与实验](#ch10) |

<a name="labs"></a>

### 实验导航

[01 字符生成的错位检查](#lab01) · [02 比较四条记忆路径](#lab02) · [03 门控、方向与正则化的对照](#lab03) · [04 反例，下一字符来自哪里](#lab04) · [05 把 GRUCell 的权重拆成三组](#lab05) · [06 重放同一前缀，验证缓存与填充](#lab06)

[07 手算两个键的加权读取](#lab07) · [08 从零实现四头前向](#lab08) · [09 交换词序，观察编码器的对称性](#lab09) · [10 用自动求导检查信息可见范围](#lab10)

[11 填空、分类和续写的标签表](#lab11) · [12 解码参数的单变量对照](#lab12) · [13 区别左填充、右填充和空请求](#lab13)

[14 将 BIO 标签对齐子词](#lab14) · [15 三步 Viterbi 与穷举核对](#lab15) · [16 严格的实体级 F1](#lab16) · [17 测试八条问法与拒答](#lab17) · [18 诊断首位错误和阈值错误](#lab18)

<a name="setup"></a>

## 使用说明与公共准备

[下载完整仓库](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)，解压后按[环境说明](../README.md#run)安装 `part-03/requirements.txt`。从仓库根目录或 `part-03` 运行。先执行一次下面的准备块，随后可以独立复做任意实验。

语料来自字符生成、英文影评和客服作业。为让实验能在 CPU 上离线完成，使用微型循环网络、自写注意力、固定 logits 和可检查的简化检索。它们用于验证计算与接口，不代表预训练 BERT、GPT 或 Sentence-BERT 的效果。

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

ROOT = Path("part-03") if Path("part-03/data").is_dir() else Path(".")
DATA = ROOT / "data"
assert (DATA / "films.csv").is_file(), "请从仓库根目录或 part-03 运行"

def table(name):
    return pd.read_csv(DATA / (name + ".csv"), encoding="utf-8-sig")
```

---

<a name="ch07"></a>

## 07　RNN、LSTM、GRU 与序列任务

**[阅读讲义　RNN、LSTM、GRU 与序列任务](lessons/07.md)**

### 7.1　先确定哪一个方向的信息合法

[第二篇的反向传播](../part-02/README.md#bptt)只在句尾接一次损失。换成字符生成，模型每读入一个字符都要预测下一项。给定“春风吹又生”，输入是“春风吹又”，目标是“风吹又生”。第一个位置只能看到“春”，不能用整句的最后状态代替四步预测。语料切成长窗口时还要注意相邻窗口可能只差一个字符。先按文档或时间切分，再各自构窗，才能避免近乎相同的片段横跨训练和验证集。

记批量为 $B$，时间步为 $T$，词表为 $V$，隐藏宽度为 $H$。字符编号是整数，嵌入查表把 $[B,T]$ 变成 $[B,T,d]$。简单循环按行向量更新

$$
h_t=\tanh(x_tW+h_{t-1}R+b),\qquad z_t=h_tU+c.
$$

生成任务将 $[B,T,V]$ 和 $[B,T]$ 按相同顺序展开为 $BT$ 个位置。若句长不同，平均损失的分母是参与监督的位置数。整句分类则把最后有效状态送入 $H\to C$ 的读出层，分母通常是句数。把最后一步的真实字符也放进输入再预测同一位置，会得到容易复制的错误任务。

<a name="lab01"></a>

**实验 01　字符生成的错位检查**

沿用英文字符练习中的短句。跟踪第一个样本的字符对和每步损失，故意选用未训练的网络。

```python
s = "to be or not to be"
vocab = sorted(set(s))
ids = torch.tensor([vocab.index(c) for c in s])
x, y = ids[:-1][None,:], ids[1:][None,:]
torch.manual_seed(7)
emb = nn.Embedding(len(vocab), 8)
rnn = nn.RNN(8,12,batch_first=True)
h, _ = rnn(emb(x))
z = nn.Linear(12,len(vocab))(h)
print(list(zip(s[:-1],s[1:]))[:5],z.shape)
print(F.cross_entropy(z.flatten(0,1),y.flatten()).item())
assert torch.equal(x[:,1:], y[:,:-1]) and z.shape[:2]==y.shape
```

**核对结果**　目标第一个字符是 o，最后一个是 e。得分前两维为 1 和 17，损失值只说明一次前向能运行。

生成时可以把上次的状态和新生成的字符一起送入下一步，不能每步重置，也不能在已有状态之上又重复送整个前缀。不同请求之间则应清空或隔离缓存。一个有效测试是关闭随机性，对比整段一次前向和逐字符推进的最后一行得分。

### 7.2　长期记忆的梯度从哪里经过

把隐藏向量暂写成列向量，单步雅可比为 $J_t=\mathrm{diag}(1-h_t^2)R^\top$。从较早时刻传到末端的导数经过多个 $J_t$ 相乘。若每一步沿同一个方向都缩为 0.8 倍，40 步后只剩约 0.000133。若每步都是 1.15 倍，40 步后约为 268。真实网络里的方向也会变，标量示例解释的是累乘效应。裁剪可限制爆炸，无法恢复已丢失的早期信号。

LSTM 用额外的细胞状态存放信息。设 $u_t=[x_t,h_{t-1}]$，每个门独立拥有权重与偏置。

$$
\begin{aligned}
f_t&=\sigma(u_tW_f+b_f),& i_t&=\sigma(u_tW_i+b_i),\\
o_t&=\sigma(u_tW_o+b_o),& g_t&=\tanh(u_tW_g+b_g),\\
c_t&=f_t\odot c_{t-1}+i_t\odot g_t,& h_t&=o_t\odot\tanh(c_t).
\end{aligned}
$$

忘记门决定保留多少旧内容，输入门控制写入，输出门控制读出。若旧值为 2、$f=0.9,i=0.2,g=-0.5$，新值为 1.7。输出门取 0.5，暴露的状态约为 0.468。输出门接近 0 时，细胞仍能保存内容。只沿细胞直接相加的那条路径看，单步导数是 $f_t$。整网还会经过门和隐藏状态的其他路径，不能把遗忘门连乘当成全部梯度。

<a name="lab02"></a>

**实验 02　比较四条记忆路径**

将四个常数分别连乘 80 次。把纵轴改成对数尺度观察。

```python
t = np.arange(81)
fig,ax=plt.subplots(figsize=(7,3.5),layout="constrained")
for factor in [0.8,0.95,0.99,1.15]:
    path = factor**t
    print(factor,path[40],path[-1])
    ax.semilogy(t,path,label=str(factor))
ax.set(xlabel="Steps",ylabel="Magnitude",title="Direct path through time")
ax.grid(alpha=.2)
ax.legend(ncol=2)
plt.show()
```

![单步系数略有差异，累乘后会相差多个数量级。曲线不代表训练过的模型。](images/lab02.png)

*图 1　单步系数略有差异，累乘后会相差多个数量级。曲线不代表训练过的模型。*

**核对结果**　0.99 的直接路径 80 步后仍约为 0.448，而 0.8 已接近零。

GRU 把记忆和输出合成一个状态。以下约定中更新门 $z_t$ 越大越保留旧状态。其他教材也会用相反命名，照抄公式前先代入 0 和 1。

$$
r_t=\sigma(u_tW_r+b_r),\quad z_t=\sigma(u_tW_z+b_z),\quad
n_t=\tanh(x_tW_n+b_n+r_t\odot(h_{t-1}R_n+b'_n)),\quad
h_t=z_t\odot h_{t-1}+(1-z_t)\odot n_t.
$$

重置门控制旧状态对候选内容的作用。一般情况下先逐元素乘门再经过矩阵，与先投影再乘门不等价。手写单步对照 PyTorch 时需核对门的排列、两套偏置和这里的乘法顺序。

### 7.3　怎样公平地重做双向循环作业

原题分开要求尝试 GRU、双向 LSTM 和 Dropout，参考实现将双向 GRU 与 Dropout 放在同一模型里。若直接用它与原始 LSTM 比较，一次改变了三个因素。下面固定[八句影评](data/films.csv)、拆分、轮次、嵌入宽度和优化器，明确每一行与哪一行比较。

<a name="lab03"></a>

**实验 03　门控、方向与正则化的对照**

留出正负各一句。只从训练句建词表，按长度打包。用相同种子重复每个配置。

```python
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
d=table("films")
tr,te=[0,1,3,4,5,7],[2,6]
v={w:i+2 for i,w in enumerate(sorted({w for i in tr for w in d.text[i].split()}))}
rows=[torch.tensor([v.get(w,1) for w in s.split()]) for s in d.text]
x=pad_sequence(rows,batch_first=True)
lengths=torch.tensor(list(map(len,rows)))
y=torch.tensor(d.positive.to_numpy(),dtype=torch.long)

def run(kind,bi,drop,seed):
    torch.manual_seed(seed)
    e=nn.Embedding(len(v)+2,8,padding_idx=0)
    r=kind(8,12,batch_first=True,bidirectional=bi)
    head=nn.Sequential(nn.Dropout(drop),nn.Linear(12*(1+int(bi)),2))
    modules=nn.ModuleList([e,r,head])
    opt=torch.optim.Adam(modules.parameters(),lr=.02)
    def logits(idx):
        q=pack_padded_sequence(e(x[idx]),lengths[idx],batch_first=True,enforce_sorted=False)
        _,h=r(q)
        h=h[0] if isinstance(h,tuple) else h
        return head(torch.cat([h[-2],h[-1]],1) if bi else h[-1])
    for _ in range(30):
        opt.zero_grad()
        loss=F.cross_entropy(logits(tr),y[tr])
        loss.backward()
        opt.step()
    modules.eval()
    with torch.no_grad():
        return int((logits(te).argmax(1)==y[te]).sum()),sum(p.numel() for p in modules.parameters())
for typ,bi,p in [(nn.LSTM,False,0),(nn.GRU,False,0),(nn.LSTM,True,0),
                 (nn.GRU,True,0),(nn.GRU,True,.5)]:
    print(typ.__name__,bi,p,[run(typ,bi,p,s) for s in (7,42,91)])
```

**核对结果**　看单向 LSTM 对 GRU、同一种门的单向对双向、双向 GRU 加与不加 Dropout。留出集每错一句就变化 50 个百分点，不能用来宣布某个架构胜出。

`batch_first=True` 只改变输入和序列输出的布局，最终状态仍是 `[层数×方向数,B,H]`。双向单层的两行状态代表两个方向分别走完整句，拼接后分类头宽度为 $2H$。直接用 `out[:,-1]`，反向那一半通常只见过末端，短句还可能落在 PAD 上。单层循环模块的层间 Dropout 没有可连接的层，所以这里在读出头前显式添加 Dropout。双向模型参数增加，也可补一组缩窄隐藏层的近似等参数对照。

<a name="lab04"></a>

**实验 04　反例，下一字符来自哪里**

只改最后一个时刻，比较同一前缀处两个方向的状态。

```python
torch.manual_seed(9)
a=torch.randn(1,5,3)
b=a.clone()
b[:,-1]+=5
for bi in (False,True):
    r=nn.GRU(3,4,batch_first=True,bidirectional=bi).eval()
    diff=(r(a)[0][:,:4]-r(b)[0][:,:4]).abs()
    print(bi,diff.max().item())
    assert torch.allclose(diff[...,:4],torch.zeros_like(diff[...,:4]))
    if bi:
        assert diff[...,4:].max()>0
```

**核对结果**　单向前缀完全不变，双向的反向分量发生变化。双向上下文适用于整句分类，直接用于下一字符预测会看见未来。


### 7.4　跟着参数表手算一轮循环

为什么三门 GRU 并没有让整个模型缩小四分之一？在 PyTorch 的单层实现里，每种门都有输入矩阵、隐藏矩阵和两组偏置。单方向 LSTM 循环部分为 $4H(d+H+2)$，GRU 则为 $3H(d+H+2)$。这里 $H=12,d=8$，恰好相差 264。还有词嵌入和分类头。双向时矩阵复制，但嵌入共享，分类头输入宽度也随之改变。

| 配置 | 总参数 | 种子 7、42、91 下各答对几句，满分 2 |
| --- | ---: | --- |
| 单向 LSTM | 1,282 | 1、1、2 |
| 单向 GRU | 1,018 | 2、1、2 |
| 双向 LSTM | 2,362 | 1、1、1 |
| 双向 GRU | 1,834 | 1、2、1 |
| 双向 GRU，读出前丢弃一半 | 1,834 | 1、1、1 |

这是一次 CPU 复做记录。三个种子重复使用同一对句子，统计单位依然只有两条独立的留出评论。Dropout 在训练时以概率 $p$ 将激活清零，其余放大至 $1/(1-p)$ 倍以维持期望。它没有新增权重。若测试时忘记 eval，一条评论会因采样不同产生不同输出。先对同一输入重复推理，再换种子重新训练，能区分这两种波动。

<a name="lab05"></a>

**实验 05　把 GRUCell 的权重拆成三组**

从同一个 PyTorch 单元取矩阵，顺序为重置、更新、候选。比较两种重置门的放置方式。

```python
torch.manual_seed(73)
cell = nn.GRUCell(3,4)
x,h = torch.randn(2,3),torch.randn(2,4)
xr,xz,xn = F.linear(x,cell.weight_ih,cell.bias_ih).chunk(3,1)
hr,hz,hn = F.linear(h,cell.weight_hh,cell.bias_hh).chunk(3,1)
r,z = (xr+hr).sigmoid(),(xz+hz).sigmoid()
correct = z*h+(1-z)*(xn+r*hn).tanh()
other = z*h+(1-z)*(xn+F.linear(r*h,cell.weight_hh[-4:],cell.bias_hh[-4:])).tanh()
print("最大误差",float((correct-other).abs().max().detach()))
torch.testing.assert_close(correct,cell(x,h))
assert not torch.allclose(correct,other)
```

**核对结果**　按库约定先投影再逐元素相乘能精确复原。先乘重置门再投影通常会改变结果。

<a name="lab06"></a>

**实验 06　重放同一前缀，验证缓存与填充**

先对比一次完整处理与逐步传状态，再给两条不等长的句子增加三个 PAD，检查双向分类终态。

```python
from torch.nn.utils.rnn import pack_padded_sequence
torch.manual_seed(74)
x = torch.randn(2,5,3)
net = nn.GRU(3,4,batch_first=True).eval()
y,_ = net(x)
h,seq = None,[]
for col in x.split(1,dim=1):
    last,h = net(col,h)
    seq.append(last)
torch.testing.assert_close(y,torch.cat(seq,dim=1))
two = nn.GRU(3,4,batch_first=True,bidirectional=True).eval()
def final(x,lens):
    return two(pack_padded_sequence(x,lens,batch_first=True,enforce_sorted=False))[1]
short = final(x,[3,5])
long = final(F.pad(x,(0,0,0,3)),[3,5])
torch.testing.assert_close(short,long)
torch.testing.assert_close(short[:,0:1],two(x[:1,:3])[1])
print(short.shape,(short-long).abs().max().item())
```

**核对结果**　整段和逐步结果在数值容差内一致。传入真实长度后，多补 PAD 不应改变两个方向的最后状态。

<a name="ch08"></a>

## 08　手写多头注意力与 Transformer 编码器

**[阅读讲义　手写多头注意力与 Transformer 编码器](lessons/08.md)**

### 8.1　从最后一个状态到按需读取

经典编码器把整段源句压到一个定长状态。译到商品型号时，解码器可能需要重新读取源句中间的型号，译到数量时又要读另一个位置。注意力把“到哪里找”和“取出什么”拆成两步。查询 $Q$ 来自当前需求，键 $K$ 用于寻址，值 $V$ 是读出的内容。自注意力的三者来自同一序列，交叉注意力允许查询长度和被查序列长度不同。

$$
A_{ij}=\frac{\exp(s_{ij})}{\sum_{j'\ \mathrm{visible}}\exp(s_{ij'})},
\quad s_{ij}=\frac{q_i k_j^\top}{\sqrt{d_k}}+M_{ij},\qquad O=AV.
$$

对有效行，允许的位置加 0，禁止的位置加负无穷。若点积中的各项近似独立、零均值、单位方差，则和的方差约为 $d_k$。除以 $\sqrt{d_k}$ 让分数尺度不随头宽快速增大，减少 Softmax 过早饱和。这里除的是每头键的宽度，不是头数或序列长度。

<a name="lab07"></a>

**实验 07　手算两个键的加权读取**

令两个键的原始打分分别为 1 和 0，值分别为 10 和 20。比较缩放前后。

```python
q=torch.tensor([[1.,0.]])
k=torch.eye(2)
v=torch.tensor([[10.],[20.]])
s=q@k.T/math.sqrt(2)
for z in [q@k.T,s,s.masked_fill(torch.tensor([[False,True]]),-torch.inf)]:
    a=z.softmax(-1)
    print(a,a@v)
```

**核对结果**　缩放后第一项权重约 0.670，输出约 13.30。遮掉第二个位置即得到 10。

### 8.2　把拆头、掩码和合头一次写对

| 运算 | 形状 | 应检查的轴 |
| --- | --- | --- |
| 输入与三个线性投影 | 2×5×64 | 每个位置保留 64 个分量 |
| 先拆通道再转置 | 2×4×5×16 | 第二维为头，第三维为词 |
| 查询乘键的末两轴转置 | 2×4×5×5 | 行是查询，列是键 |
| 对键归一化，再乘值 | 2×4×5×16 | 每头独立读出 |
| 转回位置优先并合并 | 2×5×64 | 与残差相加前最后一维需一致 |

课程填空题中的 `split_heads`、缩放点积、`combine_heads` 各自只有几行。最隐蔽的问题是直接将原数组重排为目标形状，数字总量对了，词与头的对应关系却被打乱。正确顺序是先把最后一维分成头和通道，再交换轴。转置后用 `contiguous().view` 或 `reshape` 合并。

<a name="lab08"></a>

**实验 08　从零实现四头前向**

第二个句子只有前三个位置有效。同时遮住未来键、补齐键和补齐查询，使用 True 表示允许访问。

```python
torch.manual_seed(4)
x=torch.randn(2,5,64)
valid=torch.arange(5)[None,:]<torch.tensor([[5],[3]])
proj=nn.Linear(64,192,bias=False)
out=nn.Linear(64,64,bias=False)
def attention(x,valid):
    B,T,D=x.shape
    assert D%4==0
    def heads(z):
        return z.reshape(B,T,4,D//4).transpose(1,2)
    q,k,v=map(heads,proj(x).chunk(3,-1))
    scores=q@k.transpose(-2,-1)/math.sqrt(q.size(-1))
    lower=torch.ones(T,T,dtype=torch.bool).tril()
    ok=lower & valid[:,None,None,:] & valid[:,None,:,None]
    masked=scores.masked_fill(~ok,-torch.inf)
    safe=torch.where(ok.any(-1,keepdim=True),masked,0.)
    a=safe.softmax(-1).masked_fill(~ok,0.)
    y=(a@v).transpose(1,2).contiguous().view(B,T,D)
    return out(y),a,ok
y,a,ok=attention(x,valid)
print(y.shape,a.shape,a[1,0].sum(-1))
assert torch.allclose(a.sum(-1),valid[:,None,:].float().expand(-1,4,-1))
assert not a.masked_select(~ok).any() and torch.isfinite(y).all()
z=x.clone()
z[:,4]=100
torch.testing.assert_close(y[:,:4],attention(z,valid)[0][:,:4])
empty=attention(x,torch.zeros_like(valid))[0]
assert torch.isfinite(empty).all() and not empty.any()
fig,axes=plt.subplots(1,4,figsize=(10,2.6),layout="constrained")
for j,ax in enumerate(axes):
    ax.imshow(a[1,j].detach(),vmin=0,vmax=1,cmap="Blues")
    ax.set(title=f"Head {j+1}",xlabel="Key",ylabel="Query")
plt.show()
```

![第二个样本的四个头。空白底部两行是补齐查询，右上角是未来位置。](images/lab08.png)

*图 2　第二个样本的四个头。空白底部两行是补齐查询，右上角是未来位置。*

**核对结果**　有效行之和为 1，其他行之和为 0，所有禁位为 0。合头输出和输入同形。

全遮蔽行直接对负无穷做 Softmax 会得到未定义结果。若用统一的大负数，又可能出现均匀分布。这里先给空行一个有限输入，归一化后再将整行清零。若输出层有偏置或后续做残差相加，补齐输出还可能再次非零，所以在池化和损失前仍需按有效位置过滤。不同函数的布尔掩码含义可能相反，传参前要用一个已知答案的两词例子测试。权重行和测试应放在注意力 Dropout 之前，或在评估态执行。

### 8.3　注意力还缺什么

没有位置输入和因果限制时，自注意力对位置置换具有等变性。换序输入只会让输出随之换序，若最后又做均值池化，结果将完全相同。正弦位置编码在第 $2i$ 维放 $\sin(t/10000^{2i/D})$，下一维放对应余弦，为不同位置提供不同参照。每个位置的前馈层使用同一套权重，在通道之间组合信息。残差保留原始路径，LayerNorm 沿每个位置的特征轴计算统计量。

<a name="lab09"></a>

**实验 09　交换词序，观察编码器的对称性**

用无因果掩码的编码器，对比携带与不携带绝对位置的均值。

```python
torch.manual_seed(37)
x=torch.randn(2,5,64)
layer=nn.TransformerEncoderLayer(64,4,128,dropout=0,batch_first=True,norm_first=True).eval()
perm=[1,0,2,3,4]
t=torch.arange(5)[:,None]
angle=t/10000**(torch.arange(0,64,2)/64)
pos=torch.stack([angle.sin(),angle.cos()],-1).reshape(5,64)
with torch.no_grad():
    for p in [0,pos]:
        u=layer(x+p).mean(1)
        v=layer(x[:,perm]+p).mean(1)
        print((u-v).abs().max().item())
        assert torch.allclose(u,v,atol=1e-5)==isinstance(p,int)
```

**核对结果**　无位置时误差接近浮点舍入。重新绑定位置后两句的均值不同。交换时若连位置一起交换，会再次得到原来的对称性。

上例使用 Pre-LN，即 $Y=X+\mathrm{Attn}(\mathrm{LN}(X))$，再计算 $Z=Y+\mathrm{FFN}(\mathrm{LN}(Y))$。Post-LN 则在残差相加后做归一化。两者的状态和梯度路径不同，参数维度相同也不能据此认定检查点可直接互换。


### 8.4　在梯度里找未来信息

只看注意力热图会遗漏两类问题。第一类是某个头遮住了未来词，另一条残差或卷积分支却读取了未来。第二类是某次扰动碰巧没有改变输出，实际依赖仍存在。更严格的局部检查是取某个前缀的标量输出，对每个输入位置的嵌入求导。若前缀严格因果，后缀的偏导应精确为零。反过来，某一点的零梯度也可能只是激活饱和，因此需要与多组扰动结合使用。

<a name="lab10"></a>

**实验 10　用自动求导检查信息可见范围**

同一组 Q、K、V，先只允许读取左侧，再去掉因果约束。观察第二个位置输出对后两位置的偏导。

```python
torch.manual_seed(84)
x = torch.randn(4,3,requires_grad=True)
def grad(causal):
    scores = x@x.T/math.sqrt(3)
    if causal:
        scores = scores.masked_fill(torch.ones(4,4,dtype=torch.bool).triu(1),-torch.inf)
    result = scores.softmax(1)@x
    return torch.autograd.grad(result[1].square().sum(),x)[0].norm(dim=1)
a,b = grad(True),grad(False)
print(a,b)
assert not a[2:].any() and b[2:].min()>0
```

**核对结果**　因果版未来梯度为零。开放注意力则出现非零路径。损失只取第二个位置，避免其他查询干扰。

**算一笔内存账。** 四头、批量 2、长度 5，打分张量只有 200 个数。换成 16 头、批量 4、长度 4096，以每元素 2 字节存一张完整表，单层就需 $4\times16\times4096^2\times2$ 字节，即 2 GiB。实际实现可以按块计算以减少显式中间存储。自回归生成时还可缓存已处理前缀各层的 K 和 V。普通多头结构下，每层缓存元素约为 $2BTD$，每增加一个词需与已有键比较一次。缓存节省重复投影，无法让长上下文的每步读取量恒定。

<a name="ch09"></a>

## 09　BERT 与 GPT 的训练目标和推理方式

**[阅读讲义　BERT 与 GPT 的训练目标和推理方式](lessons/09.md)**

### 9.1　让同一个位置承担三种不同任务

以“订单 已 发货”为例。掩码语言模型可以把“已”遮住，左右同时提供线索。因果模型只能从“订单”预测“已”，再从“订单 已”预测“发货”。做整句意图分类时，三个词都是输入，只需一个“物流”标签。输入包含相同词，损失的位置和可见区域却不同。

$$
L_{\rm MLM}=-\frac1{|M|}\sum_{t\in M}\log p(x_t\mid \tilde x),\qquad
L_{\rm CLM}=-\frac1N\sum_t\log p(x_{t+1}\mid x_{\le t}).
$$

原始 BERT 的预训练还含下一句预测 NSP，判断两段是否按原文相邻。它是预训练信号，不等同于下游 FAQ 两句语义等价。MLM 可对选中词采用替换为 MASK、随机词或保留原词等策略。最容易漏掉的一步是保留原始标签，不能拿被遮掉后的 MASK 编号作为答案。

<a name="lab11"></a>

**实验 11　填空、分类和续写的标签表**

用小词表代替下载模型。分别打印遮蔽输入、预测目标、有效键以及生成任务的下一词对。

```python
tokens=["PAD","CLS","SEP","MASK","订单","已","发货","EOS"]
raw=torch.tensor([1,4,5,6,2,0])
masked=raw.clone()
masked[2]=3
labels=torch.full_like(raw,-100)
labels[2]=raw[2]
print("MLM",masked,labels,raw.ne(0))
print("分类","物流",raw.shape)
seq=torch.tensor([4,5,6,7,0])
pairs=[(tokens[a],tokens[b]) for a,b in zip(seq[:-1],seq[1:]) if b!=0]
print(pairs)
assert pairs[-1]==("发货","EOS") and labels.ne(-100).sum()==1
```

**核对结果**　注意力掩码中被替换的那个词仍为有效输入。分类头只需一个类别，生成目标包含结束符，PAD 不参与。

真实模型要核对 Tokenizer 和权重属于同一版本。`input_ids` 存词元编号，`attention_mask` 标出有效位置，部分编码模型还区分两段的 `token_type_ids`。填空读取被遮位置的词表分数，序列分类读取 $[B,C]$，自回归读取最后有效位置的 $[B,V]$。若批内右填充，直接取每行最后一列可能读到 PAD。对左填充也不能用“有效长度减一”当作物理下标。先找每行最后一个真值，或遵循模型配套的生成实现。

### 9.2　为什么温度调高了，答案却没变

温度采样令 $p_i=\exp(z_i/T)/\sum_j\exp(z_j/T)$，$T>0$。它会改变概率差距，却不会改变最大分数所在位置。纯贪心解码没有从分布中抽样。Top-K 保留固定数量，Top-P 按概率降序累积，保留**包含首次越过阈值的那一项**的最短前缀，再归一化。

<a name="lab12"></a>

**实验 12　解码参数的单变量对照**

从一组固定 logits 进行抽样。保持随机种子相同，只改一个参数。

```python
def decode(logits,temp=1,k=None,p=1):
    if logits.ndim!=1 or not logits.numel() or not torch.isfinite(logits).all():
        raise ValueError("需要有限的非空一维分数")
    if not math.isfinite(temp) or temp<=0 or not 0<p<=1 or (k is not None and (type(k) is not int or k<1)):
        raise ValueError("无效采样条件")
    s,idx=(logits/temp).sort(descending=True,stable=True)
    if k is not None:
        s[k:]=-torch.inf
    pr=s.softmax(0)
    if p<1:
        before=torch.cat([pr.new_zeros(1),pr[:-1].cumsum(0)])
        pr=pr*(before<p)
    return torch.zeros_like(pr).scatter(0,idx,pr/pr.sum())
z=torch.tensor([2.,1.5,.5,-.5])
out=[]
for cfg in [{},{"temp":.3},{"temp":1.2},{"k":2},{"p":.8}]:
    p=decode(z,**cfg)
    g=torch.Generator().manual_seed(11)
    print(cfg,p,torch.multinomial(p,6,True,generator=g))
    assert p.argmax()==0 and torch.isclose(p.sum(),torch.tensor(1.))
    out.append(p.numpy())
pd.DataFrame(out,index=["Base","Cold","Warm","K=2","P=.8"]).plot.bar(
    figsize=(7,3.4),rot=0,ylabel="Probability")
plt.tight_layout()
plt.show()
```

![每组柱子代表一次解码设置的候选分布，零高度表示被截去。](images/lab12.png)

*图 3　每组柱子代表一次解码设置的候选分布，零高度表示被截去。*

**核对结果**　贪心始终选第一项。温度低时分布更集中。低温和高温下相同的累计阈值可能留下不同数量的候选。

例子的顺序是温度、截 K、重新计算分布、截 P。换顺序可能改变样本空间。总长度上限包含已有提示时，长问题能生成的回答会更短。做对照应固定新增词元预算、终止符、解码器和随机种子，分别统计多次生成的重复片段与任务通过率。不能从一条生动的续写断言某个温度更好。


### 9.3　批量生成前做一次位置审计

如果每行最后一列都取出来，左填充通常恰好成功，右填充短句却会把 PAD 当作预测位置。反过来，按有效长度减一取下标，遇到左填充会读得过早。两种取法都能在全等长测试里通过。把三种输入放在同一个批次，更容易证明取值逻辑是否正确。

<a name="lab13"></a>

**实验 13　区别左填充、右填充和空请求**

为每个物理位置写上唯一编号，在有效位中找最大下标。全空输入先行拒绝。

```python
mask = torch.tensor([[1,1,0,0],[0,0,1,1],[0,0,0,0]],dtype=torch.bool)
positions = torch.arange(mask.size(1)).expand_as(mask)
last = positions.masked_fill(~mask,-1).max(1).values
logits = torch.arange(3*4*5).reshape(3,4,5)
ok = last>=0
rows = logits[ok,last[ok]]
print(last,rows)
assert last.tolist()==[1,3,-1] and rows[:,0].tolist()==[5,35]
```

**核对结果**　前两行都含两个词元，实际应取下标 1 和 3。第三行无有效位，不能借负索引读取末尾。

填充决定本批张量如何对齐，截断决定哪些信息在进入模型前已经丢失，上下文上限决定模型能处理的总长度。预算 128，系统说明 24、历史 70、问题 20、角色分隔符 6，合计已经 120，最多还剩 8 个位置。若业务要求预留 32 个新词，至少要缩短输入 24 个位置。优先删除过期轮次，保留问题与必要证据。按字符数估词元数会漏算特殊标记和拆词。

<a name="ch10"></a>

## 10　实体识别与 FAQ 智能问答

**[阅读讲义　实体识别与 FAQ 智能问答](lessons/10.md)**

### 10.1　一个订单号，三个不同的坐标系

[实体练习表](data/entities.csv)里“请查询订单AB123”的订单号是字符区间 $[5,10)$。若上游分词为“请、查询、订单、AB123”，它是第 4 个词。编码器把它切成 AB 与 ##123 后，首尾还可能加上特殊符号。字符坐标、词编号、模型位置不能直接交换。

<a name="lab14"></a>

**实验 14　将 BIO 标签对齐子词**

模拟快速分词器的 word_ids。首子词保留原词标签，特殊位置和后继子词忽略。

```python
row=table("entities").query("label=='ORDER'").iloc[0]
assert row.text[row.start:row.end]=="AB123"
ids=[None,0,1,2,3,3,None]
gold=[0,0,0,1]
aligned=[-100 if w is None or (i>0 and w==ids[i-1]) else gold[w]
         for i,w in enumerate(ids)]
print(aligned)
assert aligned==[-100,0,0,0,1,-100,-100]
```

**核对结果**　仅保留四个有效标签。若改成所有子词都监督，后续片段要按标注方案转换为 I-ORDER。

BIO 的 B 开始实体，I 延续同一类别，O 表示实体外。BERT 逐词分类可以同时读左右文，但独立取最大值仍可能给出非法的句首 I。BiLSTM 提供左右文发射分数，CRF 给整条标签路径评分。对序列 $y$，定义

$$
S(x,y)=s_{y_1}+\sum_t E_{t,y_t}+\sum_{t>1}A_{y_{t-1},y_t}+e_{y_T},\quad
L=\log\sum_{y'}\exp S(x,y')-S(x,y).
$$

训练时动态规划对上一步所有可能前驱做 logsumexp，解码时 Viterbi 改成最大值并保存回指。给非法转移负无穷是硬约束。仅训练可学习的转移分数并不保证永远合法。接口若要求标签都是有效类别 ID，不能直接把子词的 −100 传给 CRF。先压缩到有效词序列，再使用连续有效的长度掩码。

<a name="lab15"></a>

**实验 15　三步 Viterbi 与穷举核对**

给 O、B、I 三个标签设一个小转移表，故意让第一步最倾向 I。

```python
import itertools
E=np.array([[0.,2,3],[0.,0.,3],[2.,0.,0.]])
A=np.zeros((3,3))
A[0,2]=-np.inf
start=np.array([0.,0.,-np.inf])
score=start+E[0]
back=[]
for row in E[1:]:
    steps=score[:,None]+A
    back.append(steps.argmax(0))
    score=row+steps.max(0)
path=[int(score.argmax())]
for bp in reversed(back):
    path.insert(0,int(bp[path[0]]))
def total(y):
    return start[y[0]]+sum(E[t,k] for t,k in enumerate(y))+sum(A[i,j] for i,j in zip(y,y[1:]))
best=max(itertools.product(range(3),repeat=3),key=total)
print(E.argmax(1),path,total(path))
assert list(best)==path==[1,2,0]
```

**核对结果**　逐位最大值违反起点约束。全局最优合法路径是 B、I、O，动态规划应与枚举相同。

<a name="lab16"></a>

**实验 16　严格的实体级 F1**

故意把商品名右端缩短一个字符。匹配键同时包含原句、起点、终点与类型。

```python
rows=table("entities").query("label!='NONE'")
gold={(r.text,r.start,r.end,r.label) for r in rows.itertuples()}
pred={(s,a,b-int(k=="PRODUCT" and a==0 and s.startswith("小米")),k) for s,a,b,k in gold}
tp=len(gold&pred)
print(gold-pred,pred-gold,2*tp/(len(gold)+len(pred)))
assert tp==3
```

**核对结果**　四个真实实体中三个完全匹配，精确率与召回率均为 0.75。长度差一也会带来一对 FP 与 FN。

### 10.2　把相似问题和可回答问题分开

客服作业要求至少 20 对 FAQ。现存练习有 100 条实体问题、92 个不重复问题文本，随附 FAQ 实际为 10 对。100 个问题不能充当 100 对标准答案。复杂版训练入口使用 BiLSTM-CRF，另有 BERT 逐词脚本。要比较两者须固定同一组字符区间、拆分和去重规则，分别记录实体级指标。

原系统优先使用 Sentence-BERT，把问题与候选独立编码，候选向量提前缓存。加载失败时会走简化匹配。两者分数分布不同，应在日志中保留编码器版本和回退原因。下面显式选择字符 TF-IDF 作为离线基线，并提供相同的向量排序接口。若已有本地句编码器，替换编码步骤后保持候选、标签和指标不变。

<a name="lab17"></a>

**实验 17　测试八条问法与拒答**

仅在十个候选上拟合。正确目标为 0 的问题不应返回答案。0.32 是事先指定的演示阈值。

```python
from sklearn.feature_extraction.text import TfidfVectorizer
kb=table("faq")
test=table("queries")
vec=TfidfVectorizer(analyzer="char",ngram_range=(1,2))
D=vec.fit_transform(kb.question)
S=(vec.transform(test.text)@D.T).toarray()
top=kb.id.to_numpy()[S.argmax(1)]
pred=np.where(S.max(1)>=.32,top,0)
yes=test.gold.to_numpy()!=0
print(test.assign(score=S.max(1).round(3),answer=pred))
print("首位",sum((top==test.gold)&yes),yes.sum(),
      "接收且正确",sum((pred==test.gold)&yes),"拒答",sum((pred==0)&~yes),(~yes).sum())
assert len(kb)==10 and yes.sum()==5
```

**核对结果**　分别打印可答首位命中和无答案拒答的分子分母。检查“订单能否开票”与订单词面相似造成的误报。

如果查询是“我的订单 AB123 到哪了”，正确提取编号只是第一步。FAQ 能说明查询方法，无法证明这张订单的实时状态。下一步应验证身份与可用工具，无法核实时返回查询入口。用固定答案伪装成已查物流，会使检索命中与用户实际解决率脱节。


### 10.3　一次客服错误会怎样穿过整条链

把八条查询按照是否可答分开。5 条可答中首位正确 4 条，3 条无答案中仅拒绝 1 条。模型实际给了 6 个答案，其中 4 个正确。所以接收答案的正确率为 $4/6$，按“答对或正确拒答”计的总通过率为 $5/8$。两种数值的分母不同。

| 原问 | 最高分约值 | 发生的事 | 下一步验证 |
| --- | ---: | --- | --- |
| 快递几点到 | 0.249 | 应匹配物流时效却被拒绝 | 增加同义表达，重测可答集合首位命中 |
| 如何申请奖学金 | 0.438 | 高频问法触发了不相干候选 | 把域外问题单列，检查通用前缀的权重 |
| 订单能否开票 | 0.484 | 订单相关，但库里没有发票政策 | 补真实来源或明确转人工，不能用订单状态作答 |
| 明天会下雨吗 | 0.236 | 低分，正确拒绝 | 继续验证其他领域有无相似误匹配 |

只把门槛调低到 0.24，能让第一问进入作答路径。实际首选是 6 号“支持货到付款吗”，正确的时效答案排在第二，相差约 0.018。于是接收数从 6 增加到 7，答对数仍为 4。两条误报的分数还更高。若只允许按单个相似度阈值判断，无法同时接收 0.249 又拒绝 0.438。应把“检索哪个主题”和“有无回答所需事实”拆成两个条件。下个实验保持查询不变，单独评估排序能否覆盖正确候选。

<a name="lab18"></a>

**实验 18　诊断首位错误和阈值错误**

输出每题前两项和分差。比较两个演示阈值下的接收数与实际答对数，零接收时不给虚假的满分。

```python
from sklearn.feature_extraction.text import TfidfVectorizer
kb,queries = table("faq"),table("queries")
v = TfidfVectorizer(analyzer="char",ngram_range=(1,2))
db = v.fit_transform(kb.question)
sim = (v.transform(queries.text)@db.T).toarray()
order = np.argsort(-sim,axis=1,kind="stable")[:,:2]
best,second = np.take_along_axis(sim,order,axis=1).T
ids = kb.id.to_numpy()[order]
print(queries.assign(top=ids[:,0],runner_up=ids[:,1],gap=(best-second).round(3)))
for threshold in [.24,.32,.5,1.01]:
    accept = best>=threshold
    right = int(((ids[:,0]==queries.gold.to_numpy())&accept).sum())
    print(threshold,int(accept.sum()),right,right/accept.sum() if accept.any() else None)
```

**核对结果**　高阈值会减少接收。无匹配的反例必须继续保留，不能在这组数据上选完阈值再报告泛化能力。

**扩展设计题。** 比较长序列时，把自注意力 $T^2$ 个位置对、循环模型的逐步依赖与状态空间模型的选择性状态更新分开测。在相同硬件上记录输入长度、首个输出耗时、峰值内存和任务误差。MoE 还需报告总参数、每词激活的专家数与各专家实际负载。仅从总参数量不能推算每步运算量。

---

<a name="review"></a>

## 复做与验收

| 换一个条件 | 应出现的现象 |
| --- | --- |
| 给短句多补三项 PAD | 打包后的两个方向终态不变。比较的是评估态，同批不同长度应与逐句结果一致 |
| 把批次轴当成时间轴 | 模型可能还能跑。打乱批次后再还原，逐样本输出不应改变 |
| 只改序列最后一项 | 因果编码器较早的输出不应改变。双向编码器可以改变 |
| 令整条输入都是 PAD | 输入校验拒绝，或返回零输出并标记无效。不能把全被遮住的一行解释成均匀关注 |
| 预测的商品名少一个字 | 严格实体级匹配多一次误报和一次漏报，字符准确率可能仍很高 |
| FAQ 库增加同义问题 | 先统一答案 ID，保留无答案组，重测阈值，不用测试集挑门槛 |

**独立作业**　做一张端到端错误表。每行保存原句、截断点、有效长度、预测实体区间、检索分支、前两条候选、分数与最终动作。把错误归到最早能证实出错的一层。再只替换那一层，用未参与调参的查询复测。

[回到实验导航](#labs) · [返回课程目录](../README.md) · [下一篇　大模型训练、参数高效微调与对齐](../part-04/README.md)
