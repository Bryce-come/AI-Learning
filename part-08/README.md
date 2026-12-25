# 第八篇　综合项目复盘与结课验收

[AI 学习笔记](../README.md)　/　[上一篇](../part-07/README.md)　·　[实验手册](exercises.ipynb)　·　[配套数据](data/README.md)　·　[复做与验收](#review)

拿到一个结果，先追问它是怎样算出来的。三个项目分别从一列只有 0 和 1 的预测值、一条标为“下一天”的时间窗口和两个不同的电站均分切入。先用留存记录重建事实，再用可以公开复做的小实验验证修复方案。

### 先读分章讲义

每章可单独阅读。左列是概念、公式推导和项目解读，右列可跳到本页的代码与实验。

| 章节讲义 | 读完要能回答 | 对照实践 |
| --- | --- | --- |
| [25　从信用卡风险评分到可核查的解释](lessons/25.md) | 类别、概率与解释贡献如何在模型、ONNX 和 API 间对齐？ | [原理与实验](#ch25) |
| [26　行情分析智能体的数据核验、序列预测与文字解释](lessons/26.md) | 序列最后一天和目标日期相差几步？融合真的发生了吗？ | [原理与实验](#ch26) |
| [27　光伏发电预测的时序特征与业务评分](lessons/27.md) | 哪些站点和日期参与了均分？怎样发现时间泄漏与单位错误？ | [原理与实验](#ch27) |

<a name="labs"></a>

### 实验导航

[01 只用四格计数重建结果](#lab01) · [02 冻结切分与特征顺序](#lab02) · [03 在验证集定阈值，再打开测试集](#lab03) · [04 真实转换并核对原生、ONNX 与 API](#lab04) · [05 逐项还原分数，模拟解释超时](#lab05)

[06 用日历发现缺口并打印第一条窗口](#lab06) · [07 三段时间对照基线、GRU 和融合](#lab07) · [08 开关打开也未必融合](#lab08) · [09 核查报告的事实与目标日期](#lab09)

[10 从两个分片的汇总恢复资格清单](#lab10) · [11 改变未来检查历史是否会被污染](#lab11) · [12 重现先填补再切分的泄漏](#lab12) · [13 把 39 与 40、19:45 与 20:00 放在同一组](#lab13) · [14 两站分别训练，模型与缩放器一起回读](#lab14) · [15 从正分均值反算列出站点的平均](#lab15) · [16 手写 KNN 二分类](#lab16) · [17 手写 TF-IDF 检索](#lab17)

<a name="setup"></a>

## 使用说明与公共准备

[下载完整仓库](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)，解压后按[环境说明](../README.md#run)安装 `part-08/requirements.txt`。从仓库根目录或 `part-08` 运行。先执行一次下面的准备块，随后可以独立复做任意实验。

实录只保留混淆计数、电站分区计数与汇总值。风险特征、日期序列及两站功率数据为专门生成的教学样本。训练和引擎验算是真实执行的缩小实验。所有分类与分数仅用于程序验收。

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

ROOT = Path("part-08") if Path("part-08/data").is_dir() else Path(".")
DATA = ROOT / "data"
assert (DATA / "audit.csv").is_file(), "请从仓库根目录或 part-08 运行"

def table(name):
    return pd.read_csv(DATA / (name + ".csv"), encoding="utf-8-sig")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

def risk_fit():
    import lightgbm as lgb
    d = table("risk")
    y = d.pop("y").astype(int).to_numpy()
    a,hold = train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=25)
    b,c = train_test_split(hold,test_size=.5,stratify=y[hold],random_state=26)
    scale = StandardScaler().fit(d.iloc[a])
    x = scale.transform(d).astype("float32")
    model = lgb.LGBMClassifier(n_estimators=80,num_leaves=7,min_child_samples=15,
                               learning_rate=.12,random_state=25,verbosity=-1,n_jobs=1)
    model.fit(x[a],y[a],eval_set=[(x[b],y[b])],
              callbacks=[lgb.early_stopping(8,verbose=False)])
    return d,x,y,(a,b,c),scale,model

def risk_runtime(model):
    import onnxmltools, onnxruntime as ort
    from onnxmltools.convert.common.data_types import FloatTensorType
    proto = onnxmltools.convert_lightgbm(model,initial_types=[
        ("features",FloatTensorType([None,6]))],target_opset=15)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    return ort.InferenceSession(proto.SerializeToString(),cfg,providers=["CPUExecutionProvider"])

def probability(session,x):
    out = session.run(["probabilities"],{"features":x})[0]
    if isinstance(out,list):
        return np.array([item[1] for item in out])
    return out[:,1]

def direction(pct):
    return np.where(pct<-.8,0,np.where(pct>.8,1,2))

def solar_features(df):
    z = df.sort_values(["site","ts"]).copy()
    z["ts"] = pd.to_datetime(z.ts)
    if z.duplicated(["site","ts"]).any():
        raise ValueError("重复记录")
    g = z.groupby("site")
    if g.ts.diff().dropna().ne(pd.Timedelta(minutes=15)).any():
        raise ValueError("时间不连续")
    z["last"] = g.power.shift(1)
    z["rad1"] = g.radiation.shift(1)
    z["mean4"] = g.radiation.transform(lambda v:v.shift(1).rolling(4).mean())
    phase = 2*np.pi*(z.ts.dt.hour*60+z.ts.dt.minute)/1440
    z["sin"],z["cos"] = np.sin(phase),np.cos(phase)
    return z

def daily(frame):
    z = frame.copy()
    z["ts"] = pd.to_datetime(z.ts)
    if z.duplicated(["site","ts"]).any() or (z.capacity<=0).any():
        raise ValueError("检查主键与容量")
    if not np.isfinite(z[["power","prediction","capacity"]].to_numpy()).all():
        raise ValueError("数值缺失或无穷")
    z = z[z.ts.dt.hour.between(6,19)].copy()
    z["e2"] = ((z.prediction-z.power)/np.maximum(z.power,.2*z.capacity))**2
    a = z.groupby(["site",z.ts.dt.date]).e2.agg(["mean","size"])
    return 1-np.sqrt(a.loc[a["size"]>=40,"mean"])
```

---

<a name="ch25"></a>

## 25　从信用卡风险评分到可核查的解释

**[阅读讲义　从信用卡风险评分到可核查的解释](lessons/25.md)**

### 25.1　从一个看似很高的准确率倒查

Project A 的原始数据有 284,807 行，其中 492 个正例。核对保存的测试表和预测表时，先按相同顺序比较全部 30 个特征，56,962 行逐行相同后才合并真值与预测。若只按长度对齐，表中一次重排就能让所有指标失真。未来版本应保留不可变的样本 ID，并检查一一对应关系。特征完全相同的重复行仅靠数值无法区分身份。

| 实际类别 | 预测正 | 预测负 | 合计 |
| --- | ---: | ---: | ---: |
| 正 | 89 | 9 | 98 |
| 负 | 1,606 | 55,258 | 56,864 |
| 合计 | 1,695 | 55,267 | 56,962 |

把所有样本预测为负，准确率就超过 99.8%。实际记录牺牲了一些准确率，找回了大部分正例。若每个预测正例都交给人复核，每找到一个真阳性要看约 19 条。运营问题已经从“准确率多少”变成“按给定处理能力能查出多少”。

<a name="lab01"></a>

**实验 01　只用四格计数重建结果**

报告 precision、recall、误报率、总准确率和全部判负的准确率。区分误报率和送审样本中误报所占比例。

```python
a = table("audit").set_index(["actual","predicted"]).n
tp,fn,fp,tn = [int(a[k]) for k in [(1,1),(1,0),(0,1),(0,0)]]
n = tp+fn+fp+tn
print("送审",tp+fp,"每命中一条复核量",(tp+fp)/tp)
for name,v in {"precision":tp/(tp+fp),"recall":tp/(tp+fn),"FPR":fp/(fp+tn),
               "accuracy":(tp+tn)/n,"always_negative":(tn+fp)/n}.items():
    print(name,f"{v:.3%}")
assert (n,tp+fn,tp+fp)==(56962,98,1695)
```

**核对结果**　召回率约 90.82%，精确率约 5.25%。误报率以所有真实负例为分母，约 2.82%。

保存的 pred 只有 0 和 1。阈值从 0.2 改到 0.8，入选集合不会变。不能由这四格反推原模型的连续排序、概率校准、原阈值或完整 PR 曲线。也不能仅凭这列判断是哪一段程序写出了硬标签。需要回查模型导出与实际推理代码。

### 25.2　标签是怎么被当成分数的

原部署文件的第一个输出名为 `label`，第二个为 `probabilities`，后者是“每行一个按类别编号索引的映射”。接口对 `run(None, feed)` 的结果取 `[0]`，获得第一个输出。再取该数组首项或转成 float 也只会得到 0.0 或 1.0。应按名称取概率，确认正类约定和返回结构。若导出为二维矩阵，必须依据模型的类别顺序找列。

训练脚本还把测试集用于早停，选完最佳树数后又在同一批上报告测试 AUC。即便梯度没直接看测试标签，模型选择已经利用它们。修复时先按样本独立性划分，训练集拟合缩放器和树，验证集选择迭代轮数及阈值，最终测试只负责评估。多条记录来自同一主体或有时间先后时，还应按组或日期隔离。

$$
x_j'=\frac{x_j-\mu_j^{train}}{\sigma_j^{train}},\qquad
F_M(x)=F_0+\sum_{m=1}^{M}\eta f_m(x),\qquad
p(x)=\frac{1}{1+\exp(-F_M(x))}.
$$

树在当前预测的损失梯度上逐轮拟合修正。以二元交叉熵为例，梯度为 $p-y$，二阶项为 $p(1-p)$。叶子内的牛顿更新近似 $-\sum g_i/(\sum h_i+\lambda)$。树通常不依赖特征统一量纲，但一旦模型按缩放后的阈值训练，部署就必须重用相同变换。

<a name="lab02"></a>

**实验 02　冻结切分与特征顺序**

公共函数把合成记录分成训练、验证、测试。将输入列逆序再对齐，验证缩放只用训练集。

```python
d,x,y,(a,b,c),scale,model = risk_fit()
assert len(set(a)|set(b)|set(c))==len(d)==len(a)+len(b)+len(c)
np.testing.assert_allclose(scale.mean_,d.iloc[a].mean())
def transform(raw):
    cols = list(scale.feature_names_in_)
    if not raw.columns.is_unique or set(raw.columns)!=set(cols):
        raise ValueError("列不匹配")
    return scale.transform(raw[cols]).astype("float32")
np.testing.assert_allclose(transform(d.iloc[b,::-1]),x[b])
print(len(a),len(b),len(c),model.best_iteration_)
try:
    transform(d.drop(columns="f0"))
except ValueError:
    print("缺列已拦截")
else:
    raise AssertionError
```

**核对结果**　各 900、300、300 条。列顺序可以按清单恢复，漏列或额外列要报错。不可对已经缩放过的数组再缩放。

<a name="lab03"></a>

**实验 03　在验证集定阈值，再打开测试集**

示例规则为验证集送审不超过 30 条，先最大化命中数，再选送审更少的阈值。输出测试集混淆矩阵、AP 与梯形 PR-AUC。

```python
from sklearn.metrics import average_precision_score,precision_recall_curve,auc
d,x,y,(a,b,c),scale,model = risk_fit()
val = model.booster_.predict(x[b])
grid = []
for t in np.r_[np.inf,np.unique(val)]:
    chosen = val>=t
    grid.append((int(y[b][chosen].sum()),int(chosen.sum()),t))
hit,count,cut = max((r for r in grid if r[1]<=30),key=lambda r:(r[0],-r[1],r[2]))
p = model.booster_.predict(x[c])
cm = confusion_matrix(y[c],p>=cut,labels=[0,1])
pr,rc,_ = precision_recall_curve(y[c],p)
print(hit,count,cut,cm.tolist(),int((p>=cut).sum()))
print("AP",average_precision_score(y[c],p),"PR-AUC",auc(rc,pr))
assert count<=30 and cm.sum()==len(c)
fig,axes = plt.subplots(1,2,figsize=(8,3))
axes[0].plot([r[1] for r in grid],[r[0] for r in grid],".",color="#116a77")
axes[0].scatter(count,hit,color="#d66c38",s=60)
axes[0].set(xlabel="Validation reviews",ylabel="True positives")
axes[1].step(rc,pr,where="post",color="#116a77")
axes[1].axhline(y[c].mean(),ls="--",color="#d66c38")
axes[1].set(xlabel="Test recall",ylabel="Precision")
plt.tight_layout()
plt.show()
```

![验证集的送审数量与找回的正例，右图为独立测试集 PR 曲线](images/lab03.png)

*图 1　验证集的送审数量与找回的正例，右图为独立测试集 PR 曲线*

**核对结果**　阈值只由验证集决定。AP 用阶梯权重，梯形积分使用线性插值，两者可能不同。

复做时，验证集阈值约为 0.04119，30 个送审位置中有 21 个真阳性。冻结后在独立测试集得到 TN 266、FP 9、FN 5、TP 20。送审量变成 29，精确率 $20/29$，召回率 $20/25$，AP 约 0.7951，梯形 PR-AUC 约 0.7929。这一组的正类比例、特征和生成机制与实录不同，不能跟实录 5.25% 的精确率相减来算提升。

验证集限定 30 条不保证另一天恰好 30 条。若每天必须恰好处理固定上限，应用批内 Top-K 并定义同分策略，同时报告遗漏。若业务提供误报和漏报代价，可在验证集比较 $C_{FP}FP(t)+C_{FN}FN(t)$。这些代价与分数是否校准是不同问题。

<a name="lab04"></a>

**实验 04　真实转换并核对原生、ONNX 与 API**

将小模型导出到内存，按名字读取概率。对整个测试分区对齐，再选一条最不确定的样本经 FastAPI 验证，故意发错版本。

```python
from fastapi import FastAPI,HTTPException
from fastapi.testclient import TestClient
d,x,y,(_,_,c),scale,model = risk_fit()
session = risk_runtime(model)
assert model.classes_.tolist()==[0,1]
native = model.booster_.predict(x[c])
ort = probability(session,x[c])
np.testing.assert_allclose(ort,native,atol=2e-5,rtol=1e-5)
j = int(np.argmin(abs(native-.5)))
raw = d.iloc[c[j]].to_dict()
api = FastAPI()
@api.post("/score")
def score(payload:dict):
    features = payload.get("raw")
    if payload.get("version")!="v1" or not isinstance(features,dict) or set(features)!=set(d):
        raise HTTPException(422,"schema")
    if any(type(v) not in (int,float) or not -1e12<=v<=1e12 for v in features.values()):
        raise HTTPException(422,"value")
    z = scale.transform(pd.DataFrame([features],columns=d.columns)).astype("float32")
    return {"score":float(probability(session,z)[0]),"version":"v1"}
with TestClient(api) as client:
    r = client.post("/score",json={"raw":raw,"version":"v1"}).json()
    assert client.post("/score",json={"raw":raw,"version":"v0"}).status_code==422
label = session.run(["label"],{"features":x[c[j:j+1]]})[0]
print([o.name for o in session.get_outputs()],label,native[j],ort[j],r,max(abs(ort-native)))
assert abs(r["score"]-native[j])<2e-5 and 0<r["score"]<1
```

**核对结果**　硬标签与概率显示不同数值。三条路径概率在容差内一致。接口只收原始特征和指定版本。

这条样本很适合留作版本回归。硬标签是 1，原生分数约 0.506475861，ONNX 与 API 均约 0.506475866。若调用方临时改用 0.8 门槛，误把标签当成分数会把这条样本送审，按正确概率则不会。若只用阈值 0.5 验收分类结果，这个错误很可能被完全掩盖。

本例在演示数据上另设了宽松的数值上限以防转换溢出。真实业务应按字段分别指定范围。还要测试缺列、多列、异常量纲、重复列名和重复缩放。若 JSON 在到达服务前已把重复键折叠，普通字典无法还原，需在原始消息解析层处理。仅靠值域也无法可靠识别所有重复缩放。接口应明确声明接受原始字段，训练和服务共用同一预处理清单，并用固定输入做发布前对照。

### 25.3　解释到底解释了什么

Project B 从原生模型和缩放器出发计算树的特征贡献。对特征 $j$，Shapley 值是它加入不同特征子集时边际贡献的加权平均。若共有 $m$ 个特征，$v(S)$ 表示按选定背景分布补齐缺失特征后的模型输出期望，则

$$
\phi_j=\sum_{S\subseteq M\setminus\{j\}}
\frac{|S|!(m-|S|-1)!}{m!}\,[v(S\cup\{j\})-v(S)].
$$

本例用 LightGBM 内置的树贡献输出做加和校验，最后一列是基线。二分类下先在原始分数空间验证 $F(x)=\phi_0+\sum_j\phi_j$，再对总和施加 sigmoid。不能把每个贡献各自做 sigmoid 后相加。相关特征间如何分配贡献取决于背景假设，正贡献仅表示相对基线把模型输出推高，无法推出干预后的因果变化。

<a name="lab05"></a>

**实验 05　逐项还原分数，模拟解释超时**

用一个样本展示绝对值最大的两项贡献，保留方向。将文字生成器替换成超时函数。

```python
d,x,y,(_,_,c),scale,model = risk_fit()
z = x[c[:1]]
m = model.booster_
phi = m.predict(z,pred_contrib=True)[0]
raw = m.predict(z,raw_score=True)[0]
p = m.predict(z)[0]
assert np.isclose(phi.sum(),raw) and np.isclose(1/(1+np.exp(-raw)),p)
top = np.argsort(-abs(phi[:-1]))[:2]
facts = {"score":float(p),"base":float(phi[-1]),
         "drivers":{d.columns[k]:float(phi[k]) for k in top}}
def explain(record,writer):
    try:
        return {**record,"text":writer(copy_of(record)),"status":"ok"}
    except TimeoutError:
        return {**record,"text":None,"status":"timeout"}
def copy_of(record):
    return json.loads(json.dumps(record))
def offline(_):
    raise TimeoutError
result = explain(facts,offline)
print(result)
assert result["score"]==p and result["text"] is None
```

**核对结果**　原始分数和贡献和一致，经过 sigmoid 对齐概率。文字生成失败仍保留结构化结果和错误状态。

只展示前两项时剩余贡献不为零，报告若要求完整加和需补“其余项合计”。发布包应把特征版本、缩放器、原生模型、导出模型与阈值绑定到同一版本。ONNX 与原生模型未通过对齐时，不应拿另一棵树的贡献解释线上输出。

<a name="ch26"></a>

## 26　行情分析智能体的数据核验、序列预测与文字解释

**[阅读讲义　行情分析智能体的数据核验、序列预测与文字解释](lessons/26.md)**

### 26.1　把时间轴摊开

原项目分采集、行情汇总、特征工程、LSTM/GRU 预测和语言模型解释。读报告时先分三栏。事实栏注明数据截至何时，预测栏注明目标日期与模型，解释栏明确哪些内容来自外部信息。下文只用模拟序列练习时间对齐。

原实现先令 `labels[i]` 取第 $i+1$ 行变动率，再用 `features[i-60:i]` 配 `labels[i]`。后者最后可见的是 $i-1$ 行。把 $i=60$ 代入就能看出窗口覆盖 0 到 59，目标却在 61。末尾还补了一个震荡标签。若要预测紧邻下一期，应直接用第 60 行的实际结果做第一条目标，最后一个未知目标不参与训练。

$$
X_t=[x_{t-59},\ldots,x_t],\qquad
y_{t+1}=\begin{cases}
0&r_{t+1}<-0.8\\
1&r_{t+1}>0.8\\
2&\text{其他}
\end{cases}
$$

$r$ 的单位是百分数数值，0.8 表示 0.8%。等于边界划为震荡。若供应方给的是小数比例，应统一单位再划分类别。真实交易需要按交易日历找下一交易日，不能简单加一天。

<a name="lab06"></a>

**实验 06　用日历发现缺口并打印第一条窗口**

删除一个工作日模拟采集漏行。对比原索引和修订索引，并验证等于阈值的标签。

```python
s = table("series")
dt = pd.DatetimeIndex(pd.to_datetime(s.date))
calendar = pd.bdate_range(dt.min(),dt.max())
assert dt.is_unique and dt.equals(calendar)
print("缺失",calendar.difference(dt.delete(65)).tolist())
print(dt[0],dt[59],"修复",dt[60],"旧索引",dt[61])
targets = np.arange(60,len(s))
assert targets[-1]==269 and len(targets)==210
assert direction(np.array([-.801,-.8,.8,.801])).tolist()==[0,2,2,1]
```

**核对结果**　首个目标应紧跟第 59 行，最后一个可监督目标为第 269 行。此处只用虚拟工作日日历。

### 26.2　滚动评估和概率融合

以第 180 行为第一轮预测目标。只用截至 179 的记录拟合标准化参数、构造训练目标。预测 180 后，才允许真实第 180 行进入预测 181 的窗口。这是逐日滚动的一步预测。若一次性给出未来 30 天，该实验会泄漏期间真实输入，必须改成递推或直接多步模型。

原融合代码定义的语言模型与融合开关均为 True，注释与之不符。运行时还要看是否获得有效返回。按下跌、上涨、震荡三个固定位置，成功后组合 $p=0.7p_{seq}+0.3p_{aux}$。取最大值之前检查非负、有限、和为正以及类别顺序。辅助概率若来自生成文本，通常还要单独评估校准。

<a name="lab07"></a>

**实验 07　三段时间对照基线、GRU 和融合**

每 30 行重新训练小 GRU。在同一批目标上比较延续上一类、序列模型、附加简单规则的融合。附加分数来自模拟函数，不调用语言模型。

```python
s = table("series")
raw = s[["pct","volume"]].to_numpy()
y = direction(raw[:,0])
preds = {name:[] for name in ["previous","GRU","blend"]}
gold = []
for start in [180,210,240]:
    torch.manual_seed(26)
    a = StandardScaler().fit(raw[:start]).transform(raw)
    def windows(ids):
        return torch.tensor(np.stack([a[j-60:j] for j in ids]),dtype=torch.float32)
    x = windows(range(60,start))
    target = torch.tensor(y[60:start],dtype=torch.long)
    gru,head = nn.GRU(2,10,batch_first=True),nn.Linear(10,3)
    opt = torch.optim.Adam([*gru.parameters(),*head.parameters()],lr=.025)
    def logits(x):
        return head(gru(x)[1][-1])
    for _ in range(18):
        opt.zero_grad()
        F.cross_entropy(logits(x),target).backward()
        opt.step()
    gru.eval()
    with torch.no_grad():
        p = logits(windows(range(start,start+30))).softmax(1).numpy()
    prev = y[start-1:start+29]
    aux = np.eye(3)[prev]*.7+.1
    preds["previous"].extend(prev)
    preds["GRU"].extend(p.argmax(1))
    preds["blend"].extend((.7*p+.3*aux).argmax(1))
    gold.extend(y[start:start+30])
fig,axes = plt.subplots(1,3,figsize=(8,3))
for ax,(name,out) in zip(axes,preds.items()):
    cm = confusion_matrix(gold,out,labels=[0,1,2])
    assert cm.sum()==90
    print(name,np.trace(cm)/90,"recall",(cm.diagonal()/cm.sum(1)).round(3))
    ax.imshow(cm,cmap="Blues",vmin=0,vmax=40)
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v),ha="center",va="center",color="white" if v>21 else "black")
    ax.set(xticks=[0,1,2],yticks=[0,1,2],title=name,xlabel="Predicted")
axes[0].set_ylabel("Actual")
plt.tight_layout()
plt.show()
```

![三种方法在相同滚动目标上的混淆矩阵](images/lab07.png)

*图 2　三种方法在相同滚动目标上的混淆矩阵*

**核对结果**　每种方法都评 90 个目标。图按真实类别分行，看总准确率有没有掩盖某一类的漏判。

| 模拟序列，90 次滚动判断 | 答对数 | 下跌召回 | 上涨召回 | 震荡召回 |
| --- | ---: | ---: | ---: | ---: |
| 延续上一类 | 41 | 0.517 | 0.417 | 0.432 |
| GRU | 47 | 0.448 | 0.500 | 0.595 |
| 加权融合 | 48 | 0.517 | 0.500 | 0.568 |

融合在这次运行中净增一次命中。下跌召回增加，震荡召回下降。总量上多对一条并不说明所有类别受益，更不能说明这个差异能迁移到新时期。继续检查时应逐日配对统计“原来对而融合后错”和“原来错而融合后对”的数量。重叠的 60 步窗口会共享大量观测，不能把相邻日期当成完全独立的重复实验。

此处辅助模型只看上期类别，和 GRU 的信息来源重合。即使融合变好，也可能只是改变了决策边界。要验证外部信息价值，需按发布时间封存输入，分别比较纯序列、同数据文字改写、真正新增资料三组。保留每次原始概率与失败原因，在验证期选权重，不要在最终 90 条上反复调。

<a name="lab08"></a>

**实验 08　开关打开也未必融合**

构造禁用、超时、非法概率和正常返回。按实际执行分支记录状态，失败时保留原模型输出。

```python
def blend(base,extra,enabled):
    base = np.asarray(base,float)
    if base.shape!=(3,) or not np.isfinite(base).all() or min(base)<0 or not np.isclose(base.sum(),1):
        raise ValueError("主模型概率无效")
    if not enabled:
        return base,"disabled"
    if extra is None:
        return base,"unavailable"
    try:
        q = np.asarray(extra,float)
    except (TypeError,ValueError):
        return base,"invalid"
    if q.shape!=(3,) or not np.isfinite(q).all() or min(q)<0 or max(q)>1 or q.sum()<=0:
        return base,"invalid"
    return .7*base+.3*q/q.sum(),"fused"
base = [.2,.5,.3]
for q,on in [(None,False),(None,True),([-1,1,1],True),([.1,.2,.7],True)]:
    p,status = blend(base,q,on)
    print(status,p)
    assert np.isclose(p.sum(),1) and (status=="fused" or np.allclose(p,base))
```

**核对结果**　前三次回退，只有最后一次真正混合。未执行的辅助模型不能写入报告归因。

<a name="lab09"></a>

**实验 09　核查报告的事实与目标日期**

只准引用截至日前的统计。将基准报告中的目标日期故意提前一天，再伪造一条引用未来数据的报告。

```python
s = table("series")
def check(r):
    i = s.index[s.date==r["asof"]][0]
    return (i>=4 and i+1<len(s) and r["target"]==s.date.iloc[i+1]
            and r["source_end"]==s.date.iloc[i]
            and np.isclose(r["mean5"],s.pct.iloc[i-4:i+1].mean()))
r = dict(asof=s.date[179],source_end=s.date[179],target=s.date[180],
         mean5=s.pct.iloc[175:180].mean())
print(r,check(r))
assert check(r) and not check({**r,"target":s.date[179]})
assert not check({**r,"source_end":s.date[180]})
```

**核对结果**　两份错误报告均被拒绝。引用可以定位到生成该事实的窗口。

这个检查器只覆盖固定格式且目标已在历史日历中的回测。实时场景要从独立日历校验未来目标。遇到采集缺口、复权口径变化或未来发布的文本资料，先暂停相应路径。报告写得流畅无法弥补预测数据的时间错位。

<a name="ch27"></a>

## 27　光伏发电预测的时序特征与业务评分

**[阅读讲义　光伏发电预测的时序特征与业务评分](lessons/27.md)**

### 27.1　先还原参与评分的站点

数据分片既有采样时间索引，也有名为 StartTime 的字段。按原程序的采样时间索引切分。以 2024 年 12 月 1 日零点为界，严格小于边界的归训练，等于边界的第一条已经属于测试。单站训练少于 100 条、测试少于 10 条均跳过。

<a name="lab10"></a>

**实验 10　从两个分片的汇总恢复资格清单**

检查总行数、站点数与两侧门槛。区分训练不足和测试不足。

```python
r = table("stations")
r["reason"] = np.select([r.train<100,r.test<10],["训练不足","测试不足"],default="可训练")
print(r.groupby("reason")[["train","test"]].sum(),r.reason.value_counts())
assert r.site.nunique()==18 and r.train.sum()+r.test.sum()==200000
assert r.reason.value_counts().to_dict()=={"可训练":13,"训练不足":4,"测试不足":1}
```

**核对结果**　20 万行，18 站。4 站训练不足，1 站测试不足，13 站具备切分资格。

这 13 站通过了条数门槛。后续可能仍有特征无效、训练失败、没有有效评分日等情况。应保存每次运行的参数、数据版本和站点流水，使每站都能落入一个最终状态。禁止拿一个文件的 13 当作另一个文件的均值分母。

### 27.2　对每个特征写出最早可用时刻

本实验预测下一个 15 分钟时点的功率 $P_t$，发起时只知道 $t-1$ 及之前的观测。令 $R_t$ 为实测辐照。可以使用 $P_{t-1}$、$R_{t-1}$ 和

$$
\bar R_{t,4}=\frac14\sum_{k=1}^4 R_{t-k},\qquad
u_t=\sin(2\pi m_t/1440),\quad v_t=\cos(2\pi m_t/1440).
$$

$m_t$ 是当天的分钟数，预测时已知。正弦和余弦一起保留时刻相位，使 23:45 和 00:00 在特征空间相邻。原作业窗口使用 shift 后再 rolling，这一点值得保留。若差分直接用 $R_t-R_{t-4}$，则仍需当期实测。只有在发起时能拿到相应预报，才可替换为对应的预报字段，并留存预报发布时间。

<a name="lab11"></a>

**实验 11　改变未来检查历史是否会被污染**

先按站排序，检查每站首行。篡改一个时刻的实测值，验证当时的预测特征不变，下一行才受影响。

```python
d = table("solar")
a = solar_features(d)
assert a.groupby("site").mean4.count().tolist()==[1052,1052]
assert a.groupby("site").head(1)["last"].isna().all()
modified = d.copy()
modified.loc[100,["radiation","power"]] = 10000
b = solar_features(modified)
cols = ["last","rad1","mean4","sin","cos"]
pd.testing.assert_frame_equal(a.loc[:100,cols],b.loc[:100,cols])
print(a.loc[100:101,cols],b.loc[100:101,cols])
assert b.loc[101,"last"]==10000
```

**核对结果**　每站前 4 个窗口不完整。当前值变大后，历史和当前行的滞后特征都不变。

**原始分片复核**　18 个站共 198,272 个可以向前移动 96 行的位置，其中恰好相隔 24 小时的有 0 个。改用同站时间戳查找，20 万条中有 194,916 条能找到昨日同刻。见[逐站统计](data/intervals.csv)和[第 27 章的时间关联与推导](lessons/27.md)。

每站 15 分钟等间隔时，4 行才等于一小时。缺掉一行时 shift(4) 仍移动四行，但实际跨度变长。公共函数选择拒绝有缺口的序列。生产版可以先建时间网格、标记缺口，按允许的可用信息补值。对目标缺失单独处理，不能拿填补后的真值美化评分。

<a name="lab12"></a>

**实验 12　重现先填补再切分的泄漏**

用同一电站同一小时的历史数据和未来极大值。对比全期均值填补与仅训练期拟合。

```python
def fill(future):
    a = pd.DataFrame({"site":["P"]*4,"hour":[8]*4,"rad":[10.,12.,np.nan,future]})
    key = ["site","hour"]
    leaked = a.groupby(key).rad.transform("mean")
    fit = a.iloc[:3].groupby(key).rad.mean()
    safe = a.join(fit.rename("reference"),on=key)
    return float(leaked[2]),float(safe.reference[2])
print(fill(1000),fill(20))
assert fill(1000)[1]==fill(20)[1]==11 and fill(1000)[0]!=fill(20)[0]
```

**核对结果**　全期统计把未来的 1000 带回历史，训练期均值仍为 11。冷站还需另定无历史时的回退。

原代码按站和小时求均值填补，之后才按日期划分。在滚动模拟中，训练段内部若也要求每行严格按当时信息生成，可进一步采用仅向后的扩展统计。推理期把中途不可得的未来实测当特征，是另一个独立的泄漏来源。

**单位审计**　代码里目标乘 6。若输入是每 10 分钟的电量 kWh，除以 $1/6$ 小时能换成区间平均 kW。若是每 15 分钟电量，转换因子应为 4。若原值已是功率，就不应再乘。时间戳间隔不能代替字段说明，需对照采集定义、容量单位和站点实测。公开实验把功率和容量设为同一单位，不沿用未核实的倍率。

### 27.3　拆开 Formula3 的三个分母

取当地小时在 6 到 19 之间的记录，包含 19:45。15 分钟一条时完整日有 56 个候选点。按站、按天分组，少于 40 点跳过。若容量为 $C_i$，原项目评分为

$$
e_i=\frac{\hat P_i-P_i}{\max(P_i,0.2C_i)},\qquad
S_d=1-\sqrt{\frac{1}{n_d}\sum_{i\in d}e_i^2},\qquad
S_{station}=\frac{1}{|D|}\sum_{d\in D}S_d.
$$

先取日内均方根，再对有效日等权平均。两个有效日分别有 40 和 56 个点，仍各占一半。容量下限缓解接近零时的比值爆炸，但不会把评分裁剪到 $[0,1]$。例如容量 100、实际 5、预测 15，分母为 20，单点相对误差是 0.5。全日都是这种误差，得分为 0.5。

<a name="lab13"></a>

**实验 13　把 39 与 40、19:45 与 20:00 放在同一组**

构造 39 个有效时刻，补 19:45 刚好过线。再加入一条 20:00 的极端误差。

```python
t = pd.date_range("2024-12-01 06:00",periods=39,freq="15min").tolist()
t += [pd.Timestamp("2024-12-01 19:45"),pd.Timestamp("2024-12-01 20:00")]
a = pd.DataFrame(dict(site="P",ts=t,capacity=100.,power=5.,prediction=15.))
a.loc[40,"prediction"] = 1e6
assert daily(a.iloc[:39]).empty and daily(a).iloc[0]==.5
b = a.assign(prediction=45.)
print(daily(a),daily(b))
assert daily(b).iloc[0]==-1
```

**核对结果**　39 点时没有有效日。含 19:45 后为 0.5。20:00 不参与。把全部有效预测改成 45，分数变为负数。

原函数在完全没有有效日时返回 0，这与有效日恰好零分混在一起。复做版让空集合保持为空，汇总时标记“无有效日”。容量缺失、非正或重复时刻直接拦截。若需完全复刻旧报表，最后一层再按原约定映射，同时保留状态列。

### 27.4　训练与发布必须连同预处理一起验证

课上按站训练 XGBoost。每轮加一棵树，最小化拟合损失和树复杂度之和。采用二阶近似后，若叶节点梯度和、二阶量和分别为 $G_j,H_j$，带 L2 正则的最优叶权重为 $-G_j/(H_j+\lambda)$。增加叶数惩罚和最小子节点权重都能约束复杂度。训练损失为平方误差时，大功率点更容易主导，最终的相对误差评分却会给低功率点不同权重。必须用业务评分和基线共同验收。

<a name="lab14"></a>

**实验 14　两站分别训练，模型与缩放器一起回读**

每站使用 8 天训练、3 天测试。与“沿用上一时刻功率”比较。用临时目录保存模型和标准化参数，按列顺序重放。

```python
import tempfile
from xgboost import XGBRegressor
a = solar_features(table("solar"))
cols = ["last","rad1","mean4","sin","cos"]
results = []
for site,z in a.dropna(subset=cols).groupby("site"):
    tr,te = z[z.ts<"2024-12-01"],z[z.ts>="2024-12-01"].copy()
    sc = StandardScaler().fit(tr[cols])
    model = XGBRegressor(n_estimators=45,max_depth=3,learning_rate=.1,n_jobs=1,random_state=27)
    model.fit(sc.transform(tr[cols]),tr.power)
    te["prediction"] = model.predict(sc.transform(te[cols]))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        model.save_model(folder/"model.ubj")
        np.savez(folder/"scale.npz",cols=cols,mu=sc.mean_,scale=sc.scale_)
        restored = XGBRegressor(n_jobs=1)
        restored.load_model(folder/"model.ubj")
        with np.load(folder/"scale.npz",allow_pickle=False) as spec:
            arr = (te[spec["cols"].tolist()].to_numpy()-spec["mu"])/spec["scale"]
        np.testing.assert_allclose(restored.predict(arr),te.prediction,atol=1e-5)
    base,learned = daily(te.assign(prediction=te["last"])),daily(te)
    assert len(base)==len(learned)==3
    results.append((site,base.mean(),learned.mean()))
    if site=="P":
        te.iloc[:96].set_index("ts")[["power","last","prediction"]].plot(
            figsize=(8,3),color=["#173956","#d29549","#00846b"],style=["-","--","-"])
        plt.ylabel("Power")
        plt.tight_layout()
        plt.show()
print(results)
```

![P 站测试首日的一步预测与持续性基线](images/lab14.png)

*图 3　P 站测试首日的一步预测与持续性基线*

**核对结果**　两站各有 3 个评分日。重载前后输出一致。图中包含夜间记录，评分只使用规定小时。

两站的三日平均结果如下。P 的持续性基线约 0.7939，XGBoost 约 0.8657。Q 的基线约 0.7815，XGBoost 约 0.8471。两站等权时平均从 0.7877 变为 0.8564。图中绿色曲线比真实曲线平滑，说明在模拟辐照有随机扰动时，模型更倾向估计条件平均。只看图很难判断哪些时刻贡献最大。对每站按 $e_i^2$ 排序，分别检查晨昏时的分母和中午尖峰，才能知道应该修特征、数据还是评分实现。

若业务要在前一晚预测次日整天，就拿不到次日每个时刻的前 15 分钟实测。需要改成上一日同一时刻、历史统计与提前发布的天气预报等特征，重新构造评估。不能把这里的一步成绩贴到日前预测方案中。

<a name="lab15"></a>

**实验 15　从正分均值反算列出站点的平均**

利用留存指标表中 5 个正分站的平均和唯一负值，计算这 6 个列出站的等权均值。再试所有得分均不为正。

```python
r = table("archive").iloc[0]
assert r.negative_n==1
mean6 = (r.positive_n*r.positive_mean+r.negative_value)/(r.positive_n+1)
print(r.positive_mean,r.negative_value,mean6)
def summarize(values):
    a = np.asarray(values,float)
    pos = a[a>0]
    return {"n":len(a),"positive":len(pos),"mean":a.mean() if a.size else None,
            "positive_mean":pos.mean() if pos.size else None,
            "positive_max":pos.max() if pos.size else None}
print(summarize([-1,0]))
assert summarize([-1,0])["positive_mean"] is None and mean6<0
```

**核对结果**　正分平均约 0.7758。极端负值对整体平均影响巨大。若没有正分站，条件均值和极值应显示未定义。

| 证据 | 能确认 | 不能据此断言 |
| --- | --- | --- |
| 两个数据分片 | 18 站中 13 站过条数门槛 | 13 站全部产出得分 |
| 项目调研材料 | 记载 11 个正分站均值约 0.74，另有 2 个异常站 | 与指标 CSV 是同一次运行 |
| 留存指标表 | 5 个正分站均值 0.7758035，另列 1 个负分 −3819.8351 | 其余站点均得零分，或模型提升了约 0.036 |

如此大的负值，先抽取误差贡献最大的时刻，把真实值、预测、装机容量、换算倍率和分母逐列打印，查看是否错位、容量过小、反变换错误或单位不符。留存汇总不足以定位具体原因。原程序对正分数组求最大最小值时，若数组为空还会报错。公开版把“没有可统计项目”与数值零区分开。

<a name="exam"></a>

### 结课自测与讲师复盘

先关掉答案，手写下面两个函数。KNN 只用 NumPy，检索题手写词表与权重。完成后再用给出的反例验算。实验编号继续沿用本篇，便于在同一本手册中复做。

<a name="lab16"></a>

**实验 16　手写 KNN 二分类**

欧氏距离、稳定排序、前 K 个多数投票。保留结课参考实现中平票判 1 的约定。

```python
def knn(x,y,q,k):
    x,y,q = np.asarray(x,float),np.asarray(y),np.asarray(q,float)
    if type(k) is not int or not 1<=k<=len(x):
        raise ValueError("k 越界")
    if x.ndim!=2 or q.ndim!=2 or x.shape[1]!=q.shape[1] or y.shape!=(len(x),):
        raise ValueError("形状错误")
    if not np.isin(y,[0,1]).all() or not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("数据错误")
    out = []
    for row in q:
        d = np.sqrt(((x-row)**2).sum(1))
        ids = np.argsort(d,kind="stable")[:k]
        out.append(int(y[ids].mean()>=.5))
    return np.array(out)
x = np.array([[1,0],[0,2]])
print(knn(x,[0,1],[[0,0]],1),knn(x*[10,1],[0,1],[[0,0]],1))
assert knn([[0],[0]],[0,1],[[0]],2)[0]==1
assert knn([[0],[0]],[0,1],[[0]],1)[0]==0
for k in [0,3]:
    try:
        knn(x,[0,1],[[0,0]],k)
    except ValueError:
        continue
    raise AssertionError
```

**核对结果**　重复点按输入顺序破同距离平局。量纲放大后最近邻会改变。非法 K 在切片前报错。

单次查询计算距离 $O(nd)$，全排序 $O(n\log n)$。只取前 K 可用部分选择，但还需处理边界同距和结果顺序。若进行标准化，在训练集拟合后同时变换训练和查询，不允许各自独立拟合。

<a name="lab17"></a>

**实验 17　手写 TF-IDF 检索**

按空格分词，用平滑 IDF、归一化词频和余弦检索。词表只从文档获得，无正匹配返回空。

```python
from collections import Counter
def search(docs,query,k):
    if type(k) is not int or k<1:
        raise ValueError("k 非法")
    tokens = [s.split() for s in docs]
    df = Counter(w for row in tokens for w in set(row))
    vocab = sorted(df)
    idf = np.array([1+math.log((len(docs)+1)/(df[w]+1)) for w in vocab])
    def vec(words):
        counts = Counter(words)
        v = np.array([counts[w] for w in vocab])*idf/max(1,len(words))
        return v/max(1e-12,np.linalg.norm(v))
    q = vec(query.split())
    scores = np.array([vec(row)@q for row in tokens])
    return [int(i) for i in np.argsort(-scores,kind="stable")[:k] if scores[i]>0]
docs = ["课程 检索","课程 检索","卷积 神经 网络",""]
print(search(docs,"检索",3))
assert search(docs,"检索",3)==[0,1]
assert search(docs,"",2)==search(docs,"未知",2)==search([],"检索",1)==[]
```

**核对结果**　前两文档同分按原顺序返回。空文档、空查询和未登录词不会除零或硬凑结果。

第 15 章用字符一元与二元，第 27 章这里用预分词。若要逐项对照两个实现，先让两边共享词元、IDF、归一化和并列规则。L2 归一化后，同一非空文档所有词频除以词数的公共尺度会约掉。

**四组口试**

| 提问 | 合格回答必须包含 | 加一道追问 |
| --- | --- | --- |
| 准确率 94% 是否能上线？ | 先报类比例和全负基线，再列混淆矩阵、复核量，早停另设验证集 | 同一用户跨分区会怎样？ |
| 知识更新、输出不稳、实时查数怎么选？ | 版本化检索、结构化输出验证、带权限的工具。固定同题同底座比较 LoRA | 如果示例答案本身有错呢？ |
| 文件已上传、召回已命中，报告为何说没材料？ | 核对文件字节、解析后的目标行、最终消息内容和声明所引原文 | 何时应要求重传或停止作答？ |
| 为什么剪枝后更慢？解释超时和标签误读怎么办？ | 对齐形状、后端和延迟分布。保留已验证分数，解释单列状态。概率接口缺失时阻断错误评分 | 哪个监控量能提前发现分数只剩两个取值？ |

**项目答辩**　任选一个项目，选定一条样本，用一张流程图、一张同条件结果表和一个可重放的错误说明六件事。以下是建议评分办法，满分 100。

| 分值 | 现场展示 |
| ---: | --- |
| 10 | 需求与限制，说明预测时点、可用信息和失败代价 |
| 10 | 能独立运行的简单基线 |
| 20 | 从原始字段追到模型输入，标明切分和转换边界 |
| 20 | 指出决定输出的一段代码，手算一个可对照的中间值 |
| 20 | 用相同数据与预算验证改进，列出没有变好的指标 |
| 20 | 注入一次故障，展示识别、降级与恢复，证明没有污染旧结果 |

**第二期拓展设计题**　这些问题需要额外模型或服务。先交实验设计，不预填成绩。

| 回到哪一篇 | 控制哪些条件 | 比较什么 |
| --- | --- | --- |
| 第三篇的 Mamba 与 MoE | 固定长度阶梯、批量和精度，记录路由分布 | 状态空间模型的长度成本，专家模型总参数与实际激活量 |
| 第四篇的推理数据与量化微调 | 固定基座、留出问题与训练预算 | 保留推理字段前后正确率、输出长度、峰值显存和适配器收益 |
| 第五篇的长上下文与 GraphRAG | 同一版本语料，分别问单条、汇总和跨实体题 | 全文、混合检索与图查询的漏证据、误引和请求成本 |
| 第六、七篇的 MCP 与低代码编排 | 同一工具和权限，统一超时与重试规则 | 直接函数、协议接入与可视化工作流在确认、审计、恢复方面的差异 |

---

<a name="review"></a>

## 复做与验收

| 项目 | 最少需要展示的失败证据 | 通过标准 |
| --- | --- | --- |
| A / B | 把第一个输出当作分数的反例 | 固定一行，三端概率一致，解释失败不改变分数 |
| 序列 | 最后一日无标签，或辅助分支超时 | 日期严格对齐，按实际执行路径报告结果 |
| 光伏 | 一个不满 40 点的日子和一个负分站 | 明列分母、跳过原因、全量成绩与条件均值 |

**备课顺序**　先给学生看一条失败输出，让他们写下最可能出错的位置和可证伪的观察，再运行最小实验。基础组复现正常路径，进阶组交换时间、标签或单位，要求同一套测试能及时报错。

[回到实验导航](#labs) · [返回课程目录](../README.md) · [结课自测](#exam)
