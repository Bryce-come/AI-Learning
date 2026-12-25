# 第七篇　模型优化、推理一致性与服务部署

[AI 学习笔记](../README.md)　/　[上一篇](../part-06/README.md)　·　[实验手册](exercises.ipynb)　·　[配套数据](data/README.md)　·　[复做与验收](#review)

课程里有一组值得重做的结果。剪去三成权重，准确率没变，文件没变，推理还慢了。沿这条记录走一遍，先决定该数什么，再证明两个引擎算的是同一件事，最后让调用方能分辨正常、降级与失败。

### 先读分章讲义

每章可单独阅读。左列是概念、公式推导和项目解读，右列可跳到本页的代码与实验。

| 章节讲义 | 读完要能回答 | 对照实践 |
| --- | --- | --- |
| [22　量化与剪枝的收益怎样验证](lessons/22.md) | 一个零权重到底省下了多少字节、多少乘加？ | [原理与实验](#ch22) |
| [23　PyTorch 到 ONNX 的导出、验算与测速](lessons/23.md) | 同一个 CNN 换了引擎，批量、输出和速度分别怎么验？ | [原理与实验](#ch23) |
| [24　本地大模型、FastAPI 与容器化交付](lessons/24.md) | 本地模型离线、参数错误和上游超时由谁处理？ | [原理与实验](#ch24) |

<a name="labs"></a>

### 实验导航

[01 把课堂数字换成可解释的差值](#lab01) · [02 同一异常值影响多少通道](#lab02) · [03 检查重参数化前后](#lab03) · [04 固定输入比较四种实际表示](#lab04) · [05 恢复训练要有对照](#lab05) · [06 检查蒸馏的梯度流向](#lab06)

[07 先验图，再验接口](#lab07) · [08 四个 batch 复用相同输入](#lab08) · [09 构造通过 MSE 却改变决策的例子](#lab09) · [10 预热后对照两个引擎](#lab10)

[11 用可控上游核对请求契约](#lab11) · [12 成功、缺参、离线、超时与空答复](#lab12) · [13 把失败率和超时分开统计](#lab13)

<a name="setup"></a>

## 使用说明与公共准备

[下载完整仓库](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)，解压后按[环境说明](../README.md#run)安装 `part-07/requirements.txt`。从仓库根目录或 `part-07` 运行。先执行一次下面的准备块，随后可以独立复做任意实验。

MNIST 采用课堂原始 IDX 文件的固定小切片。实录表保留第二次课堂结果，复现实验重新训练小模型。计时使用 CPU。服务测试走进程内 HTTP 与模拟上游，默认不联网、不启动端口。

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

ROOT = Path("part-07") if Path("part-07/data").is_dir() else Path(".")
DATA = ROOT / "data"
assert (DATA / "mnist_small.npz").is_file(), "请从仓库根目录或 part-07 运行"

def table(name):
    return pd.read_csv(DATA / (name + ".csv"), encoding="utf-8-sig")

import copy, io, runpy
from time import perf_counter_ns
from torch.nn.utils import prune

def digit_model():
    torch.manual_seed(22)
    with np.load(DATA/"mnist_small.npz",allow_pickle=False) as d:
        x,y,xt,yt = [torch.from_numpy(d[k]) for k in ("train_x","train_y","test_x","test_y")]
    x,xt = x.float().flatten(1)/255,xt.float().flatten(1)/255
    net = nn.Sequential(nn.Linear(784,64),nn.ReLU(),nn.Linear(64,10))
    opt = torch.optim.Adam(net.parameters(),lr=.006)
    for _ in range(4):
        for ids in torch.randperm(len(x)).split(64):
            loss = F.cross_entropy(net(x[ids]),y[ids].long())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(),x,y.long(),xt,yt.long()

def size(net):
    buf = io.BytesIO()
    torch.save(net.state_dict(),buf)
    return buf.tell()

@torch.inference_mode()
def measure(fn,n=35):
    for _ in range(8):
        fn()
    values = []
    for _ in range(n):
        t = perf_counter_ns()
        fn()
        values.append((perf_counter_ns()-t)/1e6)
    return np.percentile(values,[50,95])

def export_pair():
    import onnx, onnxruntime as ort
    torch.manual_seed(23)
    net = nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),
        nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
        nn.Flatten(),nn.Linear(512,10)).eval()
    example = torch.randn(1,3,32,32)
    buf = io.BytesIO()
    torch.onnx.export(net,example,buf,dynamo=False,opset_version=17,
        input_names=["input"],output_names=["output"],
        dynamic_axes={"input":{0:"batch"},"output":{0:"batch"}})
    proto = onnx.load_model_from_string(buf.getvalue())
    onnx.checker.check_model(proto)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(buf.getvalue(),opt,providers=["CPUExecutionProvider"])
    return net,sess,proto

def service():
    return runpy.run_path(str(ROOT/"service.py"))
```

---

<a name="ch22"></a>

## 22　量化与剪枝的收益怎样验证

**[阅读讲义　量化与剪枝的收益怎样验证](lessons/22.md)**

### 22.1　从原始记录追到分母

| 课堂第二轮 | 准确率 | 权重稀疏度记录 | 文件大小 | 推理记录 |
| --- | ---: | ---: | ---: | ---: |
| 原始 | 94.50% | 0.00% | 0.7927 MB | 2.66 ms |
| 逐层非结构化 | 94.50% | 30.06% | 0.7927 MB | 2.99 ms |
| 全局 | 94.40% | 30.06% | 0.7927 MB | 2.91 ms |
| 渐进式 | 96.80% | 27.17% | 0.7927 MB | 2.82 ms |

这里有两个值得复核的细节。原脚本计算文件大小时除以 $1024^2$，严格讲单位是 MiB。另一个函数统计全部可训练参数，非零计数却只遍历卷积与线性层的 weight。若分母包括 bias，分子忽略 bias，未剪模型也可能产生一个小的表观稀疏度。仅凭表中的百分数无法反推每个掩码。

选择统一的统计范围 $W$，报告 $S=1-\|W\|_0/|W|$。这里 $\|W\|_0$ 代表非零元素个数。若有掩码，实际参与乘法的是 $W_{\rm orig}\odot M$。掩码中 1 的数量只给出非零数上界，原权重本身也可能为零。

<a name="lab01"></a>

**实验 01　把课堂数字换成可解释的差值**

读取实录，区分相对延迟变化、加速比和准确率百分点。再用微型网络展示混合统计范围带来的偏差。

```python
r = table("pruning").set_index("method")
r["delta_pp"] = r.accuracy_pct-r.accuracy_pct.iloc[0]
r["speedup"] = r.latency_ms.iloc[0]/r.latency_ms
print(r[["delta_pp","speedup"]].round(3))
layer = nn.Linear(3,2)
print("漏计偏置",1-layer.weight.numel()/sum(x.numel() for x in layer.parameters()))
assert r.loc["local","speedup"]<1 and r.size_mb.nunique()==1
fig,ax = plt.subplots(figsize=(6,3))
ax.bar(r.index,r.latency_ms,color=["#345678","#c96845","#e49d5d","#128676"])
for j,row in enumerate(r.itertuples()):
    ax.text(j,row.latency_ms+.05,f"{row.sparsity_pct:.2f}% sparse",ha="center",fontsize=9)
ax.set(ylabel="Recorded latency (ms)",ylim=(0,3.6))
plt.tight_layout()
plt.show()
```

![历史记录中稀疏度上升与延迟变化的对应关系](images/lab01.png)

*图 1　历史记录中稀疏度上升与延迟变化的对应关系*

**核对结果**　逐层方案耗时约增加 12.4%，加速比小于 1。渐进式的准确率差是 2.3 个百分点。

单次计时无法排除线程调度、缓存、热身和后台负载。表中渐进式还带恢复训练，不能把 2.3 个百分点归因于剪枝。想查清原因，至少加一个不剪但继续训练相同步数的对照组。

### 22.2　为什么 int8 需要比例和零点

均匀仿射量化用整数 $q$ 近似浮点 $x$：

$$
q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max}),\qquad \hat x=s(q-z).
$$

$s$ 为尺度，$z$ 为零点。对称量化可以选 $z=0$、范围 $[-127,127]$。未裁剪值的舍入误差至多约为 $s/2$。若少量异常值把尺度撑大，多数小权重会挤到相同整数格。逐输出通道估计尺度可以缓解某一行大值拖累全层的问题。

<a name="lab02"></a>

**实验 02　同一异常值影响多少通道**

比较逐张量和按行量化。全零行给单位尺度，避免除零。

```python
w = torch.tensor([[.02,.04,-.03],[9.,-.12,.25],[0.,0.,0.]])
def quant(w,per_row):
    peak = w.abs().amax(1,keepdim=True) if per_row else w.abs().max()
    scale = torch.where(peak>0,peak/127,torch.ones_like(peak))
    q = (w/scale).round().clamp(-127,127).to(torch.int8)
    return q,scale,q.float()*scale
for per in (False,True):
    q,s,restored = quant(w,per)
    print(per,q.tolist(),F.mse_loss(restored,w).item(),q.numel()+4*s.numel())
    assert ((restored-w).abs() <= s/2+1e-6).all()
```

**核对结果**　第一行小数获得更细网格。码本只有 1 字节一个值，还必须把尺度保存下来。

动态量化通常预先处理权重，运行时依据输入确定激活尺度。静态量化用代表性校准集估计激活范围，推理复用参数。量化感知训练在训练中模拟舍入和截断，允许模型适应误差。校准集应从训练或独立校准分区选取。部署前检查算子支持与回退，若每层都要来回转换格式，小批量可能更慢。本题只复原数值，后面的延迟对照另测真实 CPU 量化内核。

### 22.3　掩码移除和物理缩小是两件事

课程 CNN 用双卷积和全连接层处理 28×28 图，最大矩阵之一为 $1568\times128$。为让读者在 CPU 快速复做，下面保留同一 MNIST 任务，分类器缩为 784→64→10。输入像素除以 255。模型按相同种子训练，之后用深拷贝隔离各方案。

<a name="lab03"></a>

**实验 03　检查重参数化前后**

在第一层剪掉绝对值最小的 30%。检查状态字典、掩码、有效非零数与移除掩码后的真实张量形状。

```python
net,_,_,xt,yt = digit_model()
p = copy.deepcopy(net)
before = size(p)
prune.l1_unstructured(p[0],"weight",amount=.3)
with torch.no_grad():
    a = p(xt)
print(list(p[0].state_dict()),before,size(p))
effective = p[0].weight_orig*p[0].weight_mask
prune.remove(p[0],"weight")
print(p[0].weight.shape,torch.count_nonzero(p[0].weight).item(),size(p))
assert torch.equal(effective,p[0].weight) and torch.allclose(a,p(xt))
assert p[0].weight.shape == net[0].weight.shape
```

**核对结果**　带掩码的归档可能更大。移除后保留零值，矩阵仍为 64×784，输出与带掩码时一致。

逐层选择保证每层按指定比例剪去，全局选择把多层参数排在一起，可能集中伤害小幅值的某一层。渐进式若每次剪去剩余权重比例 $p$，连续 $k$ 次理想稀疏度为 $1-(1-p)^k$。例如三次各剪 10% 得 27.1%。真实记录还受舍入、统计范围和原有零值影响。恢复训练要保持掩码，提前移除可能让零值重新长回来。

<a name="lab04"></a>

**实验 04　固定输入比较四种实际表示**

同时比较稠密、全局幅值剪枝、删去隐藏单元、动态量化。打印逻辑权重数、非零、归档字节、正确率与每批 32 个样本的延迟。

```python
net,_,_,xt,yt = digit_model()
sparse = copy.deepcopy(net)
prune.global_unstructured([(sparse[j],"weight") for j in [0,2]],
                          pruning_method=prune.L1Unstructured,amount=.3)
for j in [0,2]:
    prune.remove(sparse[j],"weight")
keep = net[0].weight.norm(dim=1).topk(45).indices
thin = nn.Sequential(nn.Linear(784,45),nn.ReLU(),nn.Linear(45,10)).eval()
with torch.no_grad():
    thin[0].weight.copy_(net[0].weight[keep])
    thin[0].bias.copy_(net[0].bias[keep])
    thin[2].weight.copy_(net[2].weight[:,keep])
    thin[2].bias.copy_(net[2].bias)
models = {"dense":net,"zeros":sparse,"thin":thin}
if torch.backends.quantized.engine in {"x86","fbgemm","qnnpack","onednn"}:
    models["int8"] = torch.ao.quantization.quantize_dynamic(net,{nn.Linear},dtype=torch.qint8)
rows = []
for name,m in models.items():
    ws = [m[j].weight().dequantize() if name=="int8" else m[j].weight for j in (0,2)]
    n = sum(w.numel() for w in ws)
    nz = sum(torch.count_nonzero(w).item() for w in ws)
    acc = (m(xt).argmax(1)==yt).float().mean().item()
    med,p95 = measure(lambda:m(xt[:32]))
    rows.append([name,n,nz,1-nz/n,size(m),acc,med,p95])
print(pd.DataFrame(rows,columns=["name","n","nz","s","bytes","acc","p50","p95"]).round(4))
assert rows[0][1]==rows[1][1] and rows[2][1]<rows[0][1]
```

**核对结果**　只有切片重建同步缩小前后两层。量化权重还原成浮点后统计非零数，兼顾零点。速度受 CPU 支持影响。

下面是一组本机复做结果，大小指把状态字典保存到内存后的字节数。注意归档字节还受元数据和对齐影响。最后两列以 300 个测试样本为分母，1 个样本就能带来约 0.33 个百分点的变化。

| 表示 | 逻辑权重 | 非零权重 | 归档字节 | 答对 | 正确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 50,816 | 50,816 | 205,789 | 270 | 90.00% |
| zeros | 50,816 | 35,571 | 205,853 | 271 | 90.33% |
| thin | 35,730 | 35,730 | 145,437 | 272 | 90.67% |
| int8 | 50,816 | 49,970 | 54,669 | 271 | 90.33% |

这里 int8 也有零，因为舍入会把一些近零值映射到零点。不能据此断言执行过剪枝。对照两种剪枝，zeros 甚至比 thin 少 159 个非零值，归档却大约多 60 KB。关键区别在于 thin 的中间维从 64 变成 45。若只统计非零值，反而会选错较小的文件。

稠密线性层的乘加量近似 $B d_{\rm in}d_{\rm out}$。仅把数值置零，普通内核仍遍历这些位置。稀疏格式还要存索引。假设每个非零 FP32 值配一个 32 位列号，忽略行指针时也要稀疏度超过一半才比原矩阵省空间。卷积若删输出通道，还要同步更新下一层输入通道、归一化层和残差分支。

<a name="lab05"></a>

**实验 05　恢复训练要有对照**

从同一初始模型复制两个分支。使用相同顺序继续训练一轮，一支保持掩码。

```python
net,x,y,xt,yt = digit_model()
for pruned in [False,True]:
    m = copy.deepcopy(net)
    if pruned:
        prune.l1_unstructured(m[0],"weight",amount=.3)
    def correct():
        return int((m.eval()(xt).argmax(1)==yt).sum())
    base = correct()
    opt = torch.optim.SGD(m.parameters(),lr=.02)
    m.train()
    for xx,yy in zip(x.split(64),y.split(64)):
        opt.zero_grad()
        F.cross_entropy(m(xx),yy).backward()
        opt.step()
    print(pruned,base,correct(),len(yt))
    if pruned:
        assert torch.count_nonzero(m[0].weight[m[0].weight_mask==0])==0
```

**核对结果**　记录每支训练前后的正确数。训练后验证被掩蔽的权重仍为零，不能只挑最高的结果报告。

这次未剪分支从 270/300 变成 273/300，保留首层掩码的分支从 268/300 变成 271/300。两个分支都多答对 3 个。只报告第二行会把继续训练的共同收益错误归给剪枝。这里是首层剪枝，不能和上一题全局剪枝后的 271/300 混成一次运行。

这是机制演示。若据此选择剪枝率或训练轮数，应另从训练段划出验证样本，测试集只在方案固定后评一次。

### 22.4　蒸馏改变训练信号

教师可能同时给 3 和 8 较高的分，硬标签只保留一个类别。学生以较高温度 $T$ 学习类别间的相对关系。记 $p_T=\operatorname{softmax}(z_{\rm teacher}/T)$，$q_T$ 同理。常用目标为

$$
(1-\alpha)CE(y,z_{\rm student})+\alpha T^2D_{\rm KL}(p_T\Vert q_T).
$$

高温使概率差异缩小，链式求导又引入 $1/T$，乘 $T^2$ 有助于维持软目标梯度量级。教师切换评估模式并停止梯度。类别顺序和预处理必须一致。

<a name="lab06"></a>

**实验 06　检查蒸馏的梯度流向**

学生只用 16 个隐藏单元。反传一次，检查 KL 的输入是学生对数概率、目标是教师概率。

```python
teacher,x,y,_,_ = digit_model()
teacher.zero_grad(set_to_none=True)
student = nn.Sequential(nn.Linear(784,16),nn.ReLU(),nn.Linear(16,10))
temp = 3
with torch.no_grad():
    p = (teacher(x[:32])/temp).softmax(1)
logits = student(x[:32])
soft = F.kl_div((logits/temp).log_softmax(1),p,reduction="batchmean")
loss = .4*F.cross_entropy(logits,y[:32])+.6*temp**2*soft
loss.backward()
print(loss.item(),student[0].weight.grad.norm().item())
assert all(w.grad is None for w in teacher.parameters()) and student[0].weight.grad.norm()>0
```

**核对结果**　只有学生获得梯度。单步损失不能证明学生已达到教师精度。

<a name="ch23"></a>

## 23　PyTorch 到 ONNX 的导出、验算与测速

**[阅读讲义　PyTorch 到 ONNX 的导出、验算与测速](lessons/23.md)**

### 23.1　把六步作业拆成独立的验收条件

本章改用原推理作业的三通道 CNN。它和上一章的手写数字分类器是两个任务。随机权重足以验证算子数值对齐，无法验证业务准确率。公共准备的 `export_pair` 完成前三个准备动作。

1. 定义 3→16→32 的两个卷积层。输入按 NCHW 排布，两次 3×3 卷积用 padding 1，空间尺寸仍为 32×32。池化到 4×4 后展平为 512，输出 10 个 logits。
2. 用同一权重切到 eval，再导出动态 batch。原答案为 opset 11，本实验在固定环境显式使用 17 并选用传统导出路径。这个数指定的是算子语义版本，和 Runtime 包版本各有用途。
3. 用 checker 校验图，创建会话，读取输入输出名称、形状和 provider。动态轴只在第 0 维，不能据此传任意宽高。
4. 给两边完全相同的 FP32 数组，PyTorch 进入无梯度推理，ONNX Runtime 按名字取输出。
5. 分批量比较误差、类别和阈值两侧的差异。
6. 分别预热，比较相同计时范围，另测冷启动和序列化。

<a name="lab07"></a>

**实验 07　先验图，再验接口**

列出导出图的算子、输入布局、输出名称和实际提供程序。尝试将 NHWC 当 NCHW 传入。

```python
net,sess,proto = export_pair()
spec = sess.get_inputs()[0]
print(spec.name,spec.shape,spec.type,sess.get_outputs()[0].name,sess.get_providers())
print([n.op_type for n in proto.graph.node])
assert spec.shape==["batch",3,32,32]
try:
    sess.run(["output"],{"input":np.zeros((1,32,32,3),np.float32)})
except Exception as exc:
    assert "dimension" in str(exc).lower()
    print(type(exc).__name__)
else:
    raise AssertionError("错误布局未被拒绝")
```

**核对结果**　会话会拒绝错误布局。动态 batch 并未放开通道或空间维度。

### 23.2　平均误差、最坏误差和业务误差

对共 $N$ 个输出元素，$MSE=N^{-1}\sum_i(y_i-\hat y_i)^2$，最大绝对误差 $E_\infty=\max_i|y_i-\hat y_i|$。逐元素验收可采用 $|\hat y_i-y_i|\le a+r|y_i|$。真值接近零时绝对容差主导，尺度很大时需看相对误差。先核对形状，防止广播让程序算出了一个貌似合理的数字。

<a name="lab08"></a>

**实验 08　四个 batch 复用相同输入**

先核对形状和有限值，再做 MSE、最大误差、逐元素与类别对照。

```python
net,sess,_ = export_pair()
rows = []
for b in [1,4,8,16]:
    x = torch.randn(b,3,32,32)
    with torch.inference_mode():
        ref = net(x).numpy()
    test = sess.run(["output"],{"input":x.numpy()})[0]
    assert ref.shape==test.shape==(b,10) and np.isfinite(test).all()
    d = ref.astype(float)-test
    mse = (d*d).mean()
    rows.append([b,np.sqrt(mse),abs(d).max(),(ref.argmax(1)!=test.argmax(1)).sum()])
    np.testing.assert_allclose(test,ref,rtol=1e-4,atol=1e-5)
    assert mse<1e-5
errors = pd.DataFrame(rows,columns=["batch","RMS","max","flips"]).set_index("batch")
print(errors)
errors[["RMS","max"]].plot.bar(rot=0,figsize=(6,3),color=["#037971","#d27a48"])
plt.ylabel("Logit difference")
plt.tight_layout()
plt.show()
```

![各批量的误差量级，RMS 与最大误差使用同一单位](images/lab08.png)

*图 2　各批量的误差量级，RMS 与最大误差使用同一单位*

**核对结果**　四种批量都应输出 B×10。具体浮点误差依 CPU 实现而变。

<a name="lab09"></a>

**实验 09　构造通过 MSE 却改变决策的例子**

在一万个分数中只改动一个靠近阈值的样本。

```python
ref = np.full(10000,.1)
ref[0] = .499
new = ref.copy()
new[0] = .501
mse = np.mean((ref-new)**2)
flips = np.flatnonzero((ref>=.5)!=(new>=.5))
print(mse,flips)
assert mse<1e-5 and flips.tolist()==[0]
```

**核对结果**　MSE 为 $4\times10^{-10}$，却能让一个决策改变。验收还需查看决策边界附近的样本。

若对图像做了不同的 RGB/BGR 排列、缩放或标准化，两边的张量在模型入口就不同。把第一处分歧停在输入检查，比先怀疑算子实现更快。只有输入一致仍超差时再逐层导出中间节点，对照激活、池化、归一化与展平顺序。

### 23.3　吞吐的分母不能写错

一批 $B$ 个样本耗时 $L_B$ 毫秒。摊销单样本时间 $L_B/B$，吞吐约 $1000B/L_B$ 个样本每秒。在线用户还要等待凑批、排队和网络，单个请求感知的时间可能接近整批耗时甚至更长。

<a name="lab10"></a>

**实验 10　预热后对照两个引擎**

输入生成、模型导出、线程池初始化与会话创建不计入本次稳态耗时。交替改变引擎顺序。

```python
net,sess,_ = export_pair()
rows = []
for j,b in enumerate([1,4,8,16]):
    x = torch.randn(b,3,32,32)
    feed = {"input":x.numpy()}
    methods = [("torch",lambda:net(x)),("ort",lambda:sess.run(["output"],feed))]
    for name,call in methods[::1 if j%2==0 else -1]:
        med,p95 = measure(call)
        rows.append([name,b,med,p95,med/b,1000*b/med])
times = pd.DataFrame(rows,columns=["engine","batch","p50","p95","ms_each","samples_s"])
print(times.round(4))
fig,axes = plt.subplots(1,2,figsize=(8,3.2))
for ax,field,label in zip(axes,["p50","samples_s"],["Batch (ms)","Samples / second"]):
    times.pivot(index="batch",columns="engine",values=field).plot(
        ax=ax,marker="o",color=["#037971","#d27a48"])
    ax.set(ylabel=label,xticks=[1,4,8,16])
plt.tight_layout()
plt.show()
```

![同一批量下把整批毫秒与估计吞吐分别画出](images/lab10.png)

*图 3　同一批量下把整批毫秒与估计吞吐分别画出*

**核对结果**　同时打印单批中位数、P95、每样本摊销毫秒和按中位数估计的吞吐。不要把本机排名当作固定结论。

**怎样读计时表。** 在生成图的一次 CPU 测量中，批量 1 的 PyTorch 中位数约 0.248 毫秒，ORT 约 0.097 毫秒。到批量 4 时，PyTorch 整批约 0.690 毫秒，摊到每个样本约 0.172 毫秒。它的吞吐提高了，但整批等待也变长了。即使前向提速 2 倍，若它原先只占请求总耗时的 30%，端到端加速比也仅为 $1/(0.7+0.3/2)\approx1.18$。把文件读取、排队和序列化都算进一张耗时分解表，才能判断下一步应改模型还是服务。

GPU 调用通常异步返回，计时前后都要同步，或者使用设备事件。说明是否包含主机与显存间拷贝。CPU 限制双方线程后仍要记录硬件、并发数和电源状态。35 次只能做快速核验，可靠尾延迟需要更长的持续测试。图是一次运行的样本，重新执行以自己的表为准。

<a name="ch24"></a>

## 24　本地大模型、FastAPI 与容器化交付

**[阅读讲义　本地大模型、FastAPI 与容器化交付](lessons/24.md)**

### 24.1　画出一次请求经过的进程

本地部署课有两条常被混在一起的路线。

`用户 → Chatbox → Ollama → 已安装模型`

`业务脚本 → FastAPI → 预处理与预测 → 可选的 Ollama 文字解释`

Chatbox 是交互客户端，Ollama 提供模型运行时。客户端能聊天，只证明第一条链在该客户端的配置下可用。业务进程可能在容器里，看到的本机地址不同。先核对客户端选择的协议、服务基地址、已安装的完整模型名，再对照实际发出的 JSON。原生聊天接口与兼容接口的路径和返回字段要成套使用。

本地推理要自己承担权重装载、内存、并发、升级和可用性。外部服务还需明确哪些字段允许离开应用、请求超时时如何退回已验证的结构化结果。无论采用哪条路径，模型解释都不能改写预测分数。

<a name="lab11"></a>

**实验 11　用可控上游核对请求契约**

导入随篇服务，用 MockTransport 截获 Python 请求。检查模型名、对话角色、非流式输出和返回字段。

```python
import httpx
api = service()
def upstream(req):
    body = json.loads(req.content)
    assert req.url.path=="/api/chat" and body["stream"] is False
    assert body["model"]=="class-demo" and body["messages"]==[{"role":"user","content":"探针"}]
    return httpx.Response(200,json={"message":{"content":"模拟回执"}})
with httpx.Client(transport=httpx.MockTransport(upstream),base_url="http://localhost:11434") as c:
    reply = api["local_client"](c,"class-demo")("探针")
    print(reply)
    assert reply=="模拟回执"
```

**核对结果**　一次请求得到一次完整 message。没有调用真实 Ollama，模型名只是测试标记。

### 24.2　让错误可以被调用方识别

[服务实现](service.py)使用依赖注入，默认运行一个固定响应。`/health` 只说明进程能回答请求，`/ready` 只检查是否已装配生成器。生产版可增加一次低频模型探针并缓存最近结果，避免每次健康检查触发昂贵推理。课堂预测服务的容器检查只请求 URL，若客户端遇到 500 仍正常退出，容器可能误报健康。应主动验证 HTTP 状态和响应字段。

<a name="lab12"></a>

**实验 12　成功、缺参、离线、超时与空答复**

对真实 FastAPI 路由发进程内请求。验证输入失败不会触发上游，错误详情不带原始异常内容。

```python
from fastapi.testclient import TestClient
api = service()
calls = []
def provider(text):
    calls.append(text)
    if text=="慢":
        raise TimeoutError("内部信息")
    if text=="断":
        raise ConnectionError("内部信息")
    return "" if text=="空" else "模拟成功"
with TestClient(api["create_app"](provider)) as c:
    for q,status in [("测",200),("  ",422),("慢",504),("断",502),("空",502)]:
        r = c.post("/ask",json={"text":q})
        print(status,r.status_code)
        assert r.status_code==status and "内部信息" not in r.text
    assert calls==["测","慢","断","空"]
with TestClient(api["create_app"](None)) as c:
    assert c.get("/health").status_code==200 and c.get("/ready").status_code==503
    assert c.post("/ask",json={"text":"测试"}).status_code==503
```

**核对结果**　正常为 200，非法输入 422，未装配 503，上游超时 504，上游连接失败或坏响应 502。

<a name="lab13"></a>

**实验 13　把失败率和超时分开统计**

模拟六次调用，保留请求序号、状态和耗时。按可重试性分组，不写入用户文本。

```python
codes = [200,422,504,502,200,503]
times = [15,2,5000,12,17,1]
log = [{"id":i,"status":s,"ms":t} for i,(s,t) in enumerate(zip(codes,times))]
counts = pd.Series([r["status"]//100 for r in log]).value_counts()
print(counts.to_dict(),sum(r["status"]==504 for r in log))
assert counts.to_dict()=={2:2,4:1,5:3}
```

**核对结果**　2 个成功、1 个调用方错误、3 个服务侧失败。相同参数重试 422 不会修复缺字段。

若接口唯一职责是生成文字，发生超时应返回明确错误。若预测已完成、文字解释可选，可以返回结构化分数与 `explanation_status=timeout`，禁止编造解释。第八篇把这条规则接入风险评分案例。对于写入类工具，还要按第六篇查看原回执，避免重复写入。

### 24.3　常驻服务和一次性训练有不同的结束条件

| 项目 | 常驻预测 | 一次性训练 |
| --- | --- | --- |
| 输入 | 请求、只读模型、预处理配置 | 数据目录、站点参数、截止日 |
| 网络 | 样例映射 8000 到服务 8000 | 单次命令一般无需入站端口 |
| 挂载 | 版本化权重和缩放器只读 | 输入只读，输出另挂可写目录 |
| 成功 | 持续可用，探针与样例推理通过 | 退出码正常，模型、指标和清单完整 |
| 失败 | 摘除实例并回滚到匹配版本 | 保留日志，避免半成品覆盖已发布模型 |

原发电项目的 Compose 默认命令带 `--help`。打印帮助后退出 0 只能说明入口脚本可启动。若绑定整个项目到 `/app`，镜像中预置的文件会被挂载内容遮住。工作目录、文件权限、输出持久化和配置注入要逐一检查。

**本地复做**　在本篇目录执行 `python -m uvicorn service:app --host 127.0.0.1 --port 8000`。浏览器打开 `http://127.0.0.1:8000/docs`，试 `POST /ask` 请求 `{"text":"样例"}`。默认明确回复“离线示例，未连接模型”。验证后停止进程释放端口。

**容器复做**　安装 Docker 并启动引擎后，在本篇目录执行 `docker build -t course-api:demo .`，再执行 `docker run --rm -p 127.0.0.1:8000:8000 course-api:demo`。使用同一请求核对。查看 [Dockerfile](Dockerfile) 与[服务专用依赖](service-requirements.txt)，镜像只复制服务需要的文件，不把训练集或实验环境打进去。构建需要能获取基础镜像和依赖。本章的自动测试不要求 Docker。

**连接自有运行时**　用已安装模型的完整名称替换实验中的示例名。将使用 MockTransport 的客户端换成真实基地址的长生命周期客户端，把 `local_client(client, model)` 传给 `create_app`，服务停机时关闭连接池。若运行时与 API 在不同容器，按部署网络使用服务名。容器内的 localhost 指向当前容器。只在有权限的环境确认连通，配置和密钥从运行环境注入。

---

<a name="review"></a>

## 复做与验收

| 交付物 | 必须同时记录 |
| --- | --- |
| 剪枝对照 | 统计范围、形状、非零数、文件字节、精度、同批次延迟、恢复训练次数 |
| 导出验算 | 权重来源、opset、输入布局、后端、四组批量、误差上限与耗时分布 |
| 服务故障演练 | 输入、状态码、返回体、是否调用上游、是否允许重试 |

**答辩**　如果只能优先做一项优化，先用真实请求分解排队、预处理、计算和返回的占比。报告在固定准确率与延迟预算下能支持的吞吐，给出一个会触发回滚的条件。

[回到实验导航](#labs) · [返回课程目录](../README.md) · [下一篇　综合项目复盘与结课验收](../part-08/README.md)
