# 第一篇　机器学习基础与数据工程

[AI 学习笔记](../README.md)　/　[实验手册](exercises.ipynb)　·　[配套数据](data/README.md)　·　[复做与验收](#review)

同样是 **94%**，第一周的成绩作业里，100 人中有 94 人及格。到了分类作业，模型把 1,000 条记录全部判成负类，也能答对 940 条，却漏掉了全部 60 个正例。两道题可以从同一个动作开始讲起，先把百分比还原成计数，写清谁进了分母。

沿着这条线，先检查成绩表的每一行，再追踪近邻投票的每一票，最后算清项目里每一次误报和漏报的代价。可先读独立讲义，再按实验编号复做。

### 先读分章讲义

每章可单独阅读。左列是概念、公式推导和项目解读，右列可跳到本页的代码与实验。

| 章节讲义 | 读完要能回答 | 对照实践 |
| --- | --- | --- |
| [01　Python、NumPy、Pandas 与可视化](lessons/01.md) | 为何 204 行拼回去变成了 212 行？均值和方差各用什么分母？ | [原理与实验](#ch01) |
| [02　回归、分类与聚类如何选型](lessons/02.md) | 换单位会改变系数排序吗？两种聚类怎样比较？ | [原理与实验](#ch02) |
| [03　特征工程、集成学习与评估陷阱](lessons/03.md) | 先挑最高分再报告它，会高估多少？如何隔离调参和评估？ | [原理与实验](#ch03) |

<a name="labs"></a>

### 实验导航

[01 成绩表的两个分母](#lab01) · [02 数组广播与统计轴](#lab02) · [03 分组和索引对齐](#lab03) · [04 员工表清洗审计](#lab04) · [05 分布与散点图](#lab05)

[06 三套房的最小二乘](#lab06) · [07 房价基线与残差](#lab07) · [08 追查近邻投票](#lab08) · [09 改变计量单位](#lab09) · [10 商场客户分群](#lab10)

[11 训练折内搜索](#lab11) · [12 多项式回归与过拟合](#lab12) · [13 单树、森林与提升](#lab13) · [14 折外阈值与告警成本](#lab14) · [15 风控项目的四格计数](#lab15) · [16 缺测与时间对齐](#lab16)

## 使用说明与公共准备

- **只想阅读**可以从目录直接进入案例。每节先提出一个问题，再给出可手算的例子或可执行的程序。三张插图、结果表和篇末自测都能直接在本页查看。
- **想动手复现**可以[下载完整仓库](https://github.com/Bryce-come/AI-Learning/archive/refs/heads/main.zip)，解压后按[环境说明](../README.md#run)打开 `part-01/exercises.ipynb`。课堂示例、对照实验与历史汇总结果分开标注，成本是假设值。
- 公式中 $n$ 表示样本数，$d$ 表示特征数，$X\in\mathbb R^{n\times d}$ 的第 $i$ 行是样本 $x_i^\top$。$y_i$ 是真值，$\hat y_i$ 是预测，统一记残差 $e_i=y_i-\hat y_i$。正残差意味着模型低估。分类任务默认用 1 表示关注的正类。

<a name="setup"></a>

### 运行约定

打开实验手册，**先运行公共准备块，再任选一个编号实验**。也可以将下面的 Python 代码复制到自己的编辑器中，从仓库根目录或 `part-01` 目录运行。七份练习表随仓库提供，安装依赖后可离线运行。实验 15 直接使用四个汇总计数，无需交易明细。

```python
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, adjusted_rand_score, silhouette_score

DATA = Path("part-01/data") if Path("part-01/data/iris.csv").is_file() else Path("data")
if not (DATA / "iris.csv").is_file():
    raise FileNotFoundError("请从仓库根目录或 part-01 目录运行，并保留 data 文件夹")
```

本次复算环境为 Python 3.13.1、NumPy 2.3.1、Pandas 2.2.3、scikit-learn 1.6.1、Matplotlib 3.10.0。代码中的 `xt, yt` 为训练部分，`xv, yv` 为相应实验的留出部分。交叉验证只在指定的开发数据中做。不同软件版本、等距样本的排序和数值精度可能影响末位或并列结果，比较时保留划分、样本编号和计数。

---

<a name="ch01"></a>

## 01　Python、NumPy、Pandas 与可视化

**[阅读讲义　Python、NumPy、Pandas 与可视化](lessons/01.md)**

先从一份成绩表开始。你要交付一张成绩分布图和一个及格率。做完后，试着回答同学的追问，**图上的每根柱子包含哪些人？均分和及格率分别把谁计入了分母？**

<a name="scores"></a>

### 1.1　从一条成绩输入开始，分清缺考、零分和错误值

交互式录入可以用 `while True` 重试，`float` 把文本转成数字，`except ValueError` 处理格式错误，另用范围判断约束 0 到 100。把输入解析、求平均、评等级拆成独立函数，便于分别测试。假如求平均的函数遇到空列表就返回 `0.0`，这个值和三门课都考零分有什么区别？

前者没有足够观测，后者有三个有效观测。程序把两者压成同一个数后，下游无法恢复原意。交互程序能请人重新录入，批处理则要保留原值和失败原因。下面改用单科成绩表做批量核对，约定同一次考试每名学生只有一条成绩，空白按缺考登记，分数越界先待核。多科场景要把考试、学号、科目一起作为键。

<a name="lab01"></a>

**实验 01　先保留状态，再计算指标。** 用七行数据同时测试重复、缺考、零分和越界四种情况。

```python
def parse_score(raw):
    if not pd.api.types.is_scalar(raw) or isinstance(raw, (bool, np.bool_)):
        return np.nan, "格式错误"
    if pd.isna(raw) or str(raw).strip() in {"", "缺考"}:
        return np.nan, "缺考"
    try:
        x = float(raw)
    except (TypeError, ValueError, OverflowError):
        return np.nan, "格式错误"
    if not np.isfinite(x) or not 0 <= x <= 100:
        return np.nan, "越界"
    return x, "有效"

def grade(x):
    if pd.isna(x):
        return "待定"
    for cut, letter in [(90, "A"), (80, "B"), (70, "C"), (60, "D")]:
        if x >= cut:
            return letter
    return "F"

raw = pd.DataFrame({"学号": [1, 2, 3, 4, 5, 6, 2],
                    "原分": [90, 60, None, 0, 120, 80, 60]})
d = raw.drop_duplicates().copy()
assert d["学号"].is_unique, "同一学号仍有多条成绩，需要核对"
d["成绩"], d["状态"] = zip(*d["原分"].map(parse_score))
d["等级"] = d["成绩"].map(grade)
valid = d.loc[d["状态"].eq("有效"), "成绩"]
print(d.groupby("状态").agg(记录=("学号", "size"), 有分=("成绩", "count")))
print(len(d), len(valid), valid.mean(), valid.ge(60).mean(), valid.ge(60).sum()/len(d))
assert grade(60) == "D" and grade(59.99) == "F" and grade(90) == "A"
```

按顺序重算三次，能看见每次变化的来源。

| 阶段 | 行数 | 参与求均值的数 | 均值 | 发生了什么 |
| --- | ---: | --- | ---: | --- |
| 直接忽略空值 | 7 | 90、60、0、120、80、60 | 68.33 | 重复的 60 和越界的 120 都参与了运算 |
| 完全相同行只保留一次 | 6 | 90、60、0、120、80 | 70.00 | 删掉低于原均值的一个 60，均值上升 |
| 再隔离越界值 | 6 | 90、60、0、80 | 57.50 | 保留真实零分，120 等待核查 |

设名册集合为 $S$，有效成绩集合为 $V$，及格线为 60。用指示函数 $\mathbf 1[\cdot]$ 将“满足条件”记作 1。

$$
\bar x_V=\frac{\sum_{i\in V}x_i}{|V|}=\frac{230}{4}=57.5,\qquad
N_{\rm pass}=\sum_{i\in V}\mathbf 1[x_i\ge60]=3.
$$

**有效成绩及格率**为 $3/4=75\%$，**名册中已确认通过的比例**为 $3/6=50\%$。后者还包含一名缺考和一名待核学生，不能将剩余三人全部称为“不及格”。如果有效人数为零，应报告“无有效成绩”，同时给出待核人数。

三个容易忽视的 Python 细节会改变结果。

1. `if not scores` 对列表可判断是否为空。对单个分数写 `if not score` 会误删零分，对多元素数组求整体真假还可能报错。列表看长度，数组看 `size`，字段看 `isna`。
2. 等级判断从高到低，命中就 `return`。用 `59.99、60、69.99、70、89.99、90、100` 测边界。`f"{x:.1f}"` 只管展示，除非评分规则明确要求，别在判定前四舍五入。
3. `float("nan")`、`float("inf")` 可以成功转换。布尔值也能被转换成 0 或 1，须在转换前拒绝。转换成功只说明语法可解析，还要检查有限性和取值范围。批量导入中若空白也可能是漏录，应单列“原因未知”，不能照搬本题约定。

<a name="arrays"></a>

### 1.2　数组的轴决定“谁跟谁一起算”

用 NumPy 把十个数变成两行五列。先假设两行是两名学生，五列是五门课。`reshape` 只改变组织方式，行列在业务上代表什么由数据顺序决定。

<a name="lab02"></a>

**实验 02　算两种平均数，再构造一个本应为零的误差。**

```python
a = np.random.RandomState(42).randint(1, 101, size=10).reshape(2, 5)
print(a, a.mean(axis=0), a.mean(axis=1))
centered = a - a.mean(axis=1, keepdims=True)
assert np.allclose(centered.mean(axis=1), 0)

pred = np.array([[80], [60], [90]])
truth = np.array([80, 60, 90])
print((pred - truth).shape, ((pred - truth)**2).mean())
err = pred[:, 0] - truth
assert err.shape == (3,) and np.all(err == 0)
```

第一行是 `[52, 93, 15, 72, 61]`，第二行是 `[21, 83, 87, 75, 75]`。可以把 `axis` 理解成“这一步压掉哪一维”。

| 表达式 | 形状 | 含义 |
| --- | --- | --- |
| `a.mean(axis=0)` | `(5,)` | 压掉学生维，五科均分依次为 36.5、88、51、73.5、68 |
| `a.mean(axis=1)` | `(2,)` | 压掉科目维，两名学生的均分为 58.6、68.2 |
| `a.mean(axis=1, keepdims=True)` | `(2, 1)` | 保留单列，减法时每行减去自己的均分 |

广播从末尾维度开始比较，两个维度相同或有一个为 1 时可以扩展。`(2,5) - (2,)` 末尾 5 和 2 冲突，会报错。更难排查的是 **`(3,1) - (3,)` 会成功生成 `(3,3)`**。在实验里三个预测逐一全对，错误写法却算出 MSE 为 311.11，因为每个预测都减了每个真值。这里明确取单输出列 `pred[:, 0]`。多输出回归要保留输出维，先核对每列代表的目标，不能一律压平。

后面的 KNN 正好需要广播。一个待预测点形状为 `(d,)`，训练矩阵形状为 `(n,d)`，二者相减要让同一坐标和每行对应特征比较，再沿 `axis=1` 求和得到 $n$ 个距离。**先写出期望结果有几个数，再决定运算轴**。

### 1.3　Pandas 的索引、分组与分母

下面的表格有五名员工。假设想给每位员工补上“比本市平均工资高多少”，直接把城市均值赋给原表会怎样？

<a name="lab03"></a>

**实验 03　同一张表上比较两种均值和两种对齐方式。**

```python
df = pd.DataFrame({"城市": ["北京", "上海", "广州", "北京", "深圳"],
                   "年龄": [25, 30, 28, 35, 22],
                   "薪资": [8000, 12000, 10000, 15000, 7000]})
print(df.loc[df["城市"].eq("北京") & df["薪资"].gt(10000)])
g = df.groupby("城市")["薪资"].agg(["size", "count", "mean"])
print(g, df["薪资"].mean(), g["mean"].mean())
assert np.isclose(np.average(g["mean"], weights=g["count"]), df["薪资"].mean())
df["相对本市"] = df["薪资"] - df.groupby("城市")["薪资"].transform("mean")

out = pd.DataFrame(index=[2, 0])
pay = pd.Series([8000, 10000], index=[0, 2])
out["按标签"] = pay
out["按位置"] = pay.to_numpy()
print(out)
```

北京两人的平均数是 11,500，上海、广州、深圳分别是 12,000、10,000、7,000。按人平均为 10,400，按城市等权平均为 10,125。若第 $g$ 组有 $n_g$ 个非空工资、均值为 $\bar x_g$，则

$$
\bar x_{\mathrm{person}}=\frac{\sum_g n_g\bar x_g}{\sum_g n_g},
\qquad
\bar x_{\mathrm{city}}=\frac{1}{G}\sum_{g=1}^G \bar x_g.
$$

前者回答随机抽一名员工，后者回答随机抽一个城市再看该市平均。组内存在空工资时，`size` 统计行数，`count` 统计非空工资数。若城市本身可能缺失，先决定是否用 `groupby("城市", dropna=False)` 单列未知组。这个加权问题会在第 03 章的宏平均、站点评分中再次出现。

- **筛选**时，`.loc` 用标签或布尔条件，`.iloc` 用位置。多个条件逐项比较后用 `&` 或 `|` 连接，每个比较式加括号。需要修改子集时明确用 `df.loc[mask, col] = value`，或先 `.copy()`。
- **聚合**时，`agg` 返回每组一行，`transform("mean")` 返回与原表同索引的一列。本例北京两行的偏差为 −3,500 和 +3,500。把以城市名为索引的聚合结果直接写给整数索引会对不齐。
- **赋值**时，示例中索引 2 按标签得到 10,000，按位置却得到 8,000。仅在顺序已经核实后使用 `to_numpy()`。跨表优先按稳定主键连接，并用 `validate="one_to_one"` 或 `"many_to_one"` 检查基数，另查未匹配数和连接前后行数。

<a name="clean"></a>

### 1.4　员工表清洗实录，为什么 210 行最后还有 204 行

这份教学数据先生成 200 个模拟员工 ID，再抽 10 行复制，之后才注入缺失值和异常值。副本和原行可能只坏掉其中一条。第一次清洗先按整行去重，用中位数或众数填补，再检测异常。这个先后顺序解释了为什么不能直接从 210 减去 10。

<a name="lab04"></a>

**实验 04　读取[模拟员工原表](data/sample_data.csv)和[第一次清洗结果](data/cleaned_data.csv)，检查唯一性、完整性和取值范围。**

```python
folder = DATA
for name in ["sample_data.csv", "cleaned_data.csv"]:
    d = pd.read_csv(folder / name)
    u = d.drop_duplicates()
    conflict = u.loc[u.duplicated("ID", keep=False), "ID"]
    print(name, len(d), len(u), u["ID"].nunique(), sorted(conflict.unique().tolist()))
    print(d.isna().sum().to_dict())
    bad = (u["年龄"].lt(0) | u["工作年限"].lt(0)
           | (u["评分"].notna() & ~u["评分"].between(1, 10)))
    print(u.loc[bad, ["ID", "年龄", "工作年限", "评分"]].round(3))
```

| 检查 | 原表 | 历史清洗结果 | 说明 |
| --- | ---: | ---: | --- |
| 总行数 / 不同 ID 数 | 210 / 200 | 204 / 200 | 清掉 6 条完全相同的副本 |
| 整行去重后还有冲突的 ID | 6、90、97、192 | 6、90、97、192 | 每个 ID 仍对应两条不同记录 |
| 年龄、工资、工作年限、部门、评分的缺失数 | 6、10、4、8、6 | 0、0、0、0、0 | 完整性提高 |
| 负年龄、负工龄、评分超出 1–10，满足任一条件的行数 | 去重后 8 | 8 | 只检了这三条规则，仍有无效值 |

沿 ID 追两条记录。ID 6 原工资一条约 7,134.78，另一条 1,000,000。截尾后第二条变成约 13,798.74，两条仍冲突。ID 90 一条工龄为 0，另一条缺失，填补后成了 0 和 10。**先填补可能凭空制造两个看似都合理的答案**。因此要先保留原值、来源和时间，再决定同一实体的记录如何合并。

#### 统计上少见和业务上无效，分别怎么判断

本例比较两种检测法，第一次清洗实际用四分位边界截尾。设第 25、75 百分位为 $Q_1,Q_3$。

$$
IQR=Q_3-Q_1,\quad L=Q_1-1.5IQR,\quad U=Q_3+1.5IQR,\quad
x'=\min(U,\max(L,x)).
$$

四分位距对少数极端值较稳健。边界之外的点可以进入核查清单。把所有越界值压到边界会形成新的堆积，损失尾部差异。第一次清洗结果中最低年龄仍为 −4.125，最低工龄 −5，最高评分约 14.535。统计边界无法表达“年龄非负、评分限定在 1 到 10”这些规则。

另一种方法计算 $z=(x-\bar x)/s$，再查看 $|z|>3$ 的点。均值和标准差容易受极端值拉动，偏态工资中高薪也可能是真实观测。$s=0$ 时应单独标记常量列。复算同一列要注意 `Series.std()` 默认用 $n-1$ 作分母，`np.std` 默认用 $n$。训练用的 `StandardScaler` 也用后者。样本少时两者差异明显。

**可执行的处理次序**

1. 定义粒度。员工快照要求同一时点每人一行，月薪流水则允许每人多月。精确副本需结合来源核查，冲突记录优先采用可验证的权威值。没有依据时隔离，保留冲突原因，避免用 `keep="first"` 随机决定工资。
2. 先执行独立于样本分布的规则，如类型、单位、合法区间、时间先后。错误输入保留原列并增加标记，待核值可在建模副本中置空。真实的高额交易可能正是要识别的目标。
3. 确定评估对象后切分。中位数、众数、异常边界、低频类别表等由训练部分估计。若同一人有多行且要验证对新人的泛化，按人分组拆分。缺失标签通常退出监督训练，保留待标注清单。
4. 记录每步的输入行数、保留数、排除原因和各组比例。类别缺失可用显式“未知”或训练众数，数值缺失可用训练中位数并增加缺失指示列。对整列缺失预设回退方案。对单列做填补时，链式 `inplace=True` 可改成显式赋值，建模则交给[折内流水线](#pipeline)。

<a name="plots"></a>

### 1.5　图表要解释哪个问题

用子图布局把几个问题并排展示。折线图保留有意义的顺序，柱状图比较类别，直方图统计连续区间，散点图显示两列如何共同变化。饼图只适合互斥、合计为整体的少数类别。学生可以同时选多门课时，选课人数不应拼成一个饼。

<a name="lab05"></a>

**实验 05　同一画布放两组数据，各自写明样本量。** 左图模拟 100 名学生的成绩，右图来自[考试预测练习](data/knn_student_pass.csv)的 40 条记录。两组数据没有可用于联表的共同学生 ID。

```python
import matplotlib.pyplot as plt

s = np.random.RandomState(42).normal(75, 10, 100).clip(0, 100)
d = pd.read_csv(DATA / "knn_student_pass.csv")
print(s.mean(), s.min(), s.max(), (s >= 60).mean())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
ax[0].hist(s, bins=np.arange(0, 101, 5), edgecolor="white")
ax[0].axvline(60, color="firebrick", linestyle="--")
ax[0].set(xlabel="Score", ylabel="Students", title="Simulated scores (n=100)")
for label, g in d.groupby("是否通过"):
    ax[1].scatter(g["复习时长_小时"], g["模拟考分数"], label=f"Pass={label}")
ax[1].set(xlabel="Study hours", ylabel="Mock score", title="Exam data (n=40)")
ax[1].legend()
plt.show()
```

![成绩直方图，虚线表示均值 73.96](images/scores.png)

*图 1　上图用红线标平均分。实验 05 把参考线改到 60，便于讨论及格人数。*

模拟分数取自均值 75、标准差 10 的正态分布，随后限制在 0 到 100。本次 100 人的实际均分为 73.96，最低 48.80，最高 93.52，94 人及格。总体参数与一次抽样的统计量有差异。`clip` 会把越界观测堆在 0 或 100，若要模拟“越界就重抽”的分布，需要另外实现。为复现课堂示例中 `np.random.seed(42)` 一致，实验使用局部 `RandomState(42)`。换成 `default_rng(42)` 即使种子相同也会得到另一批数。

右图里，未通过者模拟考最高 58，通过者最低 59。未通过者复习时间最长 3.8 小时，通过者最短 4.0 小时。两列各自都能在这 40 人中找到分界。**看到近乎完美的分类结果，要先检查样本是否过于规则。** 这里的标签是“最终是否通过”，不能把左图的 60 分规则强加给右图。第 02 章会看到一名模拟考 59 分却实际通过的学生。

> **第 01 章验收**　将实验 01 的第二条 60 分副本改为 61 分。去重后学号唯一性断言应失败。若程序仍输出一个确定的及格率，先查它替你做了什么冲突处理。再把有效记录清空，确认报表能区分“无人及格”和“无人可评”。

[回到运行约定](#setup) · [进入第 02 章](#ch02)

---

<a name="ch02"></a>

## 02　回归、分类与聚类如何选型

**[阅读讲义　回归、分类与聚类如何选型](lessons/02.md)**

先写清**预测时点、可见输入、期望输出和错误代价**。同一张表可能支持好几个问题。

| 问题 | 训练时可用的答案 | 希望得到的输出 | 起步方法和对照 |
| --- | --- | --- | --- |
| 一个地区的房屋价格中位数是多少 | 有连续目标 | 带单位的数值 | 训练均值对照线性回归，再看树 |
| 学生能否通过考试 | 有历史通过标签 | 类别或通过分数 | 多数类、单阈值规则对照逻辑回归和 KNN |
| 鸢尾花属于哪种花 | 有三个品种标签 | 三类之一 | 线性分类、近邻、树在同一批花上比较 |
| 商场客户呈现哪些消费模式 | 没有预设分群标签 | 分组、中心与组内差异 | K-Means，结合轮廓系数、稳定性和解释性 |

预测具体分数用回归，预测是否及格用分类。若需求只是根据**已经公布**的成绩判断是否及格，一行规则就够了。只有在成绩尚未公布时，才需要用当时可见的复习时长、模拟考等预测。若任务变成“增加辅导能否提高通过率”，还需对照实验或其他因果识别设计，预测准确率无法直接回答。

<a name="ols"></a>

### 2.1　最小二乘，从算残差到求出那条线

假设你接手一个已有模型，预测公式为 $\hat y=120+2.6x$，面积用平方米，价格用万元。先固定这条线，逐项复核。

| 面积 $x$ | 实际 $y$ | 预测 $\hat y$ | 残差 $y-\hat y$ | 残差平方 |
| ---: | ---: | ---: | ---: | ---: |
| 80 | 320 | 328 | −8 | 64 |
| 100 | 380 | 380 | 0 | 0 |
| 120 | 430 | 432 | −2 | 4 |

残差平方和为 68，均方误差为 $68/3=22.67$ 平方万元。直线经过中间点，并不能说明它在三个点上的总误差最小。要拟合参数，设 $\hat y_i=b+wx_i$，把目标函数写出来。

$$
J(b,w)=\frac{1}{2n}\sum_{i=1}^n(b+wx_i-y_i)^2,\quad
\frac{\partial J}{\partial b}=-\frac1n\sum_i e_i,\quad
\frac{\partial J}{\partial w}=-\frac1n\sum_i x_i e_i.
$$

系数 $1/2$ 抵消求导出现的 2，不影响最优解。令两项偏导为零，先得到 $b=\bar y-w\bar x$，把它代回另一个方程。若面积有变化，便有

$$
w=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}
        {\sum_i(x_i-\bar x)^2}
=\frac{2200}{400+400}=2.75,\qquad b=101.6667.
$$

上式分子把三点相对均值的乘积求和。更便于手算的写法是 $\sum_i(x_i-\bar x)y_i=(-20)\times320+0\times380+20\times430=2200$，因为 $\sum_i(x_i-\bar x)=0$。新残差约为 −1.67、3.33、−1.67，平方和降至 16.67。题目给定的直线可用来示范给定模型的预测，若只拿这三行训练，拟合出来的参数会不同。

<a name="lab06"></a>

**实验 06　用线性代数再算一遍。**

```python
x = np.array([80., 100., 120.])
y = np.array([320., 380., 430.])
A = np.column_stack([np.ones(len(x)), x])
theta = np.linalg.lstsq(A, y, rcond=None)[0]
for w in [np.array([120., 2.6]), theta]:
    e = y - A @ w
    print(w, e, e @ e, A.T @ e)
assert np.allclose(A.T @ (y - A @ theta), 0)
```

把常数列 1 放进矩阵 $A=[\mathbf 1,X]$，截距和斜率一起放进 $\theta$。最优解满足 $A^\top(A\theta-y)=0$，意思是残差和每一列输入都正交。第一列全是 1，因此**带截距、无权重的最小二乘在训练集上的残差和应接近零**。题目给定直线的残差和为 −10，立刻能看出区别。这个检验不能照搬到测试集。

列满秩时可写 $\hat\theta=(A^\top A)^{-1}A^\top y$。实际求解用 `lstsq`，避免显式构造逆矩阵。两个特征完全重复时系数不唯一，近似重复时也可能出现系数很大、符号相反而预测稳定的现象。用梯度下降则重复执行

$$
\theta\leftarrow\theta-\eta\,A^\top(A\theta-y)/n.
$$

步长 $\eta$ 过大，损失可能来回振荡。各列尺度差得很远时，同一步长难以兼顾所有方向。先对训练特征缩放通常有利于数值优化。可以把“求解过程是否容易”和“最优预测能否更好”分开问，下一节正好有一个检验。

<a name="house"></a>

### 2.2　房价作业，为什么标准化前后分数相同

[加州房价练习表](data/california_housing.csv)共 20,640 行、8 个特征。目标 `PRICE` 用十万美元作单位，表示一个区域的房屋价格中位数。它与上节单套房屋的万元示例分开计算。我们先做多元线性回归，再检验标准化是否会改变预测。

先检查输入。CSV 中 `Population` 的均值约 1,425.48，第一行 `HouseAge` 为 41。读取这份表时不能假设每列已做零均值、单位方差变换。还要去掉目标列，避免把答案作为输入。

<a name="lab07"></a>

**实验 07　只拆一次，让三种模型面对相同的 4,128 个留出样本。** 用 8∶2 的比例和随机种子 42 划分数据，再让流水线只在训练集拟合标准化器。

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor

d = pd.read_csv(DATA / "california_housing.csv")
X, y = d.drop(columns="PRICE"), d["PRICE"]
xt, xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=42)
raw = LinearRegression()
scaled = make_pipeline(StandardScaler(), LinearRegression())
for model in [DummyRegressor(strategy="mean"), raw, scaled]:
    p = model.fit(xt, yt).predict(xv)
    print(mean_absolute_error(yv, p), np.sqrt(mean_squared_error(yv, p)),
          r2_score(yv, p))
assert np.allclose(raw.predict(xv), scaled.predict(xv))
print(pd.DataFrame({"原系数": raw.coef_, "标准化后": scaled[-1].coef_}, index=X.columns))
res = yv.to_numpy() - p
print(pd.DataFrame({"实测": yv.to_numpy(), "预测": p, "残差": res})
      .groupby(pd.qcut(p, 4), observed=True).mean())
```

#### 怎么读四个回归指标

令 $\bar y$ 为当前评估集的真值均值。绝对误差保留单位，平方误差加重大错的代价，开平方再回到价格单位。

$$
\mathrm{MAE}=\frac1n\sum_i|e_i|,\qquad
\mathrm{MSE}=\frac1n\sum_i e_i^2,\qquad
\mathrm{RMSE}=\sqrt{\mathrm{MSE}},\qquad
R^2=1-\frac{\sum_i e_i^2}{\sum_i(y_i-\bar y)^2}.
$$

| 同一留出集 | MAE | RMSE | $R^2$ |
| --- | ---: | ---: | ---: |
| 总是预测训练集均价 | 0.9061 | 1.1449 | −0.0002 |
| 原特征线性回归 | 0.5332 | 0.7456 | 0.5758 |
| 训练集标准化后线性回归 | 0.5332 | 0.7456 | 0.5758 |

线性回归的 MSE 约 0.5559，平均绝对误差约 **5.33 万美元**。RMSE 约 **7.46 万美元**，提示值得追查少量大误差。若两组残差分别是 $(2,2)$ 和 $(0,4)$，两者 MAE 都是 2，RMSE 分别为 2 和 2.83。评估时若少数大错代价特别高，RMSE 能把这两组拉开。若目标是最小化绝对误差，常数基线还可改用训练中位数。

$R^2=0.5758$ 表示相对用评估集均值作常数预测，误差平方和减少约 57.58%。它没有规定一套房“预测正确”的容许偏差。训练集均价和测试集均价略有不同，所以均值基线的 $R^2$ 可以略低于零。若真值全相同，分母为零，应单列这一组并直接报告误差。

#### 为什么缩放改变了系数，预测却没变

对每个非恒定特征作 $z_j=(x_j-\mu_j)/s_j$。将 $x_j=\mu_j+s_j z_j$ 代入原直线可得

$$
b+\sum_j w_jx_j=
\underbrace{\left(b+\sum_j w_j\mu_j\right)}_{b'}
+\sum_j\underbrace{w_js_j}_{w'_j}z_j.
$$

有截距、无正则、可逆缩放且训练矩阵满秩时，两种坐标下可表示的线性函数相同，最小二乘解给出相同的预测。实验逐项用 `np.allclose` 核对，精度远高于只看四位小数。原始 `MedInc` 系数约 0.4487，标准化后约 0.8544。前者解释其他输入固定时增加一个原始单位的预测变化，后者解释增加一个训练标准差的变化。解读绝对系数排名时要注意，跨单位的大小无法直接代表重要性，共线性也会改变这种排序。系数仅反映当前模型中的条件关联。

如果先用全表算均值和标准差再划分，模型开发过程就提前看到了测试分布。此处的代数等价恰好掩盖了流程问题。换成有正则的模型，缩放会改变系数惩罚。换成近邻，缩放会改变距离。可复用的写法是**先划分，训练时拟合缩放器，预测时复用同一对象**。

#### 残差图上的斜边从哪里来

![房价预测诊断，左为真实值对预测值，右为预测值对残差](images/housing.png)

*图 2　左图看预测是否贴近对角线，右图看残差是否围绕零线随机分布。*

左图横轴为真值，点在虚线上方代表高估。右图横轴切换为预测值，纵轴变成真值减预测值，高估就落在零线下方。排查时按以下顺序读。

1. **先找边界。** CSV 中有 965 行正好等于最大目标值 5.00001。在右图上，这些点必然满足 $e=5.00001-\hat y$，形成斜率 −1 的边。应回查目标记录上限。仅凭图形无法还原超过上限时的真实价格。
2. **再看分组残差。** 将留出集按预测值从低到高切成四个等频组，平均残差依次约为 +0.043、−0.109、−0.017、+0.098。整体接近零也可能同时存在某组高估和另一组低估。
3. **最后查极端点。** 本次有 15 个负预测，最大预测约 11.50。线性模型输出没有价格边界。先定位异常行、比值特征和外推范围，再比较变换目标、加约束或树模型。若决定截断输出，应同时报告截断前后误差。
4. **核对部署问题。** 随机切分主要回答相似区域样本间的泛化。若目标是进入未覆盖地区，按地理区域分组留出再评估。经纬度相邻的样本跨集合时，随机结果可能过于乐观。

<a name="classifiers"></a>

### 2.3　从一个线性得分出发，逻辑回归和 SVM 在学什么

先固定一个线性得分，比较概率、间隔和邻居三种决策依据。即使它们给出同一个类别，对错误的解释也会不同。

#### 逻辑回归把得分映射成概率

给定 $z=w^\top x+b$，二分类模型设正类条件概率为

$$
p=\sigma(z)=\frac{1}{1+\exp(-z)},\qquad
\log\frac{p}{1-p}=w^\top x+b.
$$

若 $z=\log 3$，则 $p=0.75$，正类与负类的概率之比为 3∶1。其他变量固定时，$x_j$ 增加 1 会让这个比值乘上 $\exp(w_j)$，对概率本身的影响取决于原先的位置。

单个二元标签出现的模型概率可写为 $p^y(1-p)^{1-y}$。独立样本的概率相乘，取负对数后相加，就得到平均二元交叉熵。利用 $\sigma'(z)=p(1-p)$，单条损失对得分的导数会约成 $p-y$。

$$
L=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)],\qquad
\nabla_w L=\frac1nX^\top(p-y).
$$

假设实际通过，预测通过概率 0.75，损失为 $-\log 0.75\approx0.288$，得分梯度为 −0.25。若实际没通过，损失约 1.386，梯度为 +0.75。梯度下降会对后一种自信的错误做更大修正。实际库实现常带正则项，数值计算要避免直接对 0 取对数。

概率映射是非线性的，但对固定阈值 $t\in(0,1)$，判正条件等价于 $w^\top x+b\ge\log(t/(1-t))$。在原始输入空间里边界仍是一张超平面。调整阈值可以移动它。要表达弯曲边界，可构造平方项、交互项或换模型。多分类可用 $p_k=\exp(z_k)/\sum_j\exp(z_j)$，实现时所有得分先减去最大值，避免指数溢出。

#### 支持向量机让边界附近留出间隔

换用 $y_i\in\{-1,+1\}$。点到超平面的有符号距离为 $(w^\top x+b)/\lVert w\rVert_2$。把两条支持平面固定为打分 $+1$ 和 $-1$，两面相距 $2/\lVert w\rVert_2$。线性软间隔 SVM 可写成

$$
\min_{w,b}\ \frac12\lVert w\rVert_2^2+
C\sum_i\max\{0,1-y_i(w^\top x_i+b)\}.
$$

带符号得分 $y_i z_i$ 若为 1.4、0.4、−0.4，铰链损失依次是 0、0.6、1.4。第二点虽然分对，离边界太近仍受罚。$C$ 越大越不愿容忍间隔违规。决定边界的关键样本称为支持向量。实验 09 的鸢尾花分类用线性核，若换成径向基核 $K(x,x')=\exp(-\gamma\lVert x-x'\rVert^2)$，$\gamma$ 越大，影响越局部，通常要与 $C$ 在同一验证流程里选择。

区分三种输出很重要。`predict` 给类别，`decision_function` 给得分，`predict_proba` 给模型估计的概率。SVM 默认得分不能直接当作“通过概率 80%”。若要按概率计算成本，需要在独立验证数据或折外预测上检查校准。

<a name="knn"></a>

### 2.4　KNN，找出参与投票的五个人

[学生数据](data/knn_student_pass.csv)每行是一名学生，输入是复习时长与模拟考分数。ID 只做追踪。KNN 保存带标签的训练样本，查询时才计算距离，找到最近的 $K$ 个邻居。等权投票下

$$
d_i^2=\sum_{j=1}^d(z_{ij}-z_j)^2,\qquad
\hat p_c(x)=\frac1K\sum_{i\in N_K(x)}\mathbf 1[y_i=c],\qquad
\hat y=\arg\max_c\hat p_c(x).
$$

平方根不改变非负距离的排序。手写实现可拆成减法、平方、按行求和、排序和投票五步。二分类标签恰好为 0 和 1 时，邻居标签的平均值等于 1 的票数占比。多分类需按类计票，不能平均类别编号。偶数 $K$ 可能平票，手写二分类若使用 `>= 0.5`，在平票时会偏向 1，和库的约定未必一致。

**先区分三组容易混淆的索引。**

| 操作 | 索引指向哪里 | 核查方式 |
| --- | --- | --- |
| 拆分后拟合 | 28 个训练位置，顺序已经打乱 | 连同行号一起切分，保留 `tr` 和 `te` |
| 调用 `kneighbors` | 返回训练矩阵内的位置 | 训练矩阵下标为 9 时，原表行号是 `tr[9]` |
| 可视化邻居 | 直接按训练位置索引全表会指向其他人 | 改用 `X[tr[pos]]`、`y[tr[pos]]` 或直接查同序训练表 |

<a name="lab08"></a>

**实验 08　先在全表上拟合缩放器作反例，再改成只用训练集拟合缩放器。** 第一轮会看到测试分布，仅作排查。最后一段使用第二轮的模型，专门挑选留出集中的边界样本。

```python
d = pd.read_csv(DATA / "knn_student_pass.csv")
X = d[["复习时长_小时", "模拟考分数"]].to_numpy()
y = d["是否通过"].to_numpy()
tr, te = train_test_split(np.arange(len(y)), test_size=0.3,
                          random_state=42, stratify=y)
j = np.argmin(abs(X[:, 0] - 4.0) + abs(X[:, 1] - 60))
print(d.iloc[j].to_dict(), j in tr)
for mode in ["全表拟合（反例）", "仅训练集"]:
    scaler = StandardScaler().fit(X if mode == "全表拟合（反例）" else X[tr])
    z = scaler.transform(X)
    m = KNeighborsClassifier(n_neighbors=5).fit(z[tr], y[tr])
    dist, pos = m.kneighbors(z[[j]])
    ids = tr[pos[0]]
    print(mode, pos[0], d.iloc[ids]["学生ID"].tolist(), y[ids], dist[0].round(3))
    print("错用全表位置", d.iloc[pos[0]]["学生ID"].tolist(), y[pos[0]])
    print(m.predict(z[[j]]), m.score(z[te], y[te]))
    sq = ((z[tr] - z[j])**2).sum(axis=1)
    manual = tr[np.argsort(sq)[:5]]
    assert set(ids) == set(manual)

q = te[np.argmin(abs(X[te, 0] - 4.0) + abs(X[te, 1] - 60))]
nbr = tr[m.kneighbors(z[[q]], return_distance=False)[0]]
print(d.iloc[q].to_dict(), d.iloc[nbr]["学生ID"].tolist(), y[nbr], m.predict(z[[q]]))
```

按与 (4 小时，60 分) 的坐标差绝对值之和，挑出 S018，复习 4.2 小时、模拟考 60。查到的训练位置为 `[9,16,26,12,13]`。在本次划分下，两种标准化方式的邻居顺序一致，距离数值有变化。

| 取数路径 | 学生 ID | 标签 | 票数 |
| --- | --- | --- | --- |
| 全表直接按训练位置取 | S010、S017、S027、S013、S014 | 0、1、0、1、1 | 3 票通过 |
| 经训练行号映射后取 | S018、S029、S014、S009、S035 | 1、1、1、0、0 | 3 票通过 |

两种取法恰好都得到 3 票。核验投票图要核对每个 ID 和距离，单看最终颜色会放过这个错误。该错误发生在画图阶段，不会改写分类器此前输出的测试预测。另一个细节是 S018 在训练集中，显式拿它去查会把距离为 0 的自己算进去。演示记忆训练样本可以这样做，检验新样本时应换人。

换成留出集的 **S023**，复习 4 小时、模拟考 59。五个邻居为 S018、S009、S029、S035、S005，票数为 2 比 3，预测未通过，真实标签为通过。12 个留出样本里这就是唯一的一次错误。误差率只差一人就变动 8.33 个百分点，适合用来说明小样本分数的不稳定。

$K$ 越小，分类边界通常越局部。绘制 1 到 15 的准确率曲线后，如果函数仍固定 `return 5`，那就只是指定了 5 个邻居。若给全体 40 人写回预测，其中还含 28 名训练样本。报告时要标明集合，选 $K$ 的正确位置见[实验 11](#pipeline)。

<a name="iris"></a>

### 2.5　同一批花，改变单位后分类结果会变吗

用 7∶3 分层划分，将逻辑回归、3 近邻、线性 SVM 和决策树放在同一张表上比较。树通过“某列是否小于一个阈值”把样本送入左右子节点，叶子内按类别频数决策。先根据算法原理猜一次，若把花萼长度这一列乘 100，哪个模型的判断最可能变？

<a name="lab09"></a>

**实验 09　原单位与放大 100 倍各跑一遍，再各自用训练集标准化后重复。** [鸢尾花表](data/iris.csv)同时有 `target` 和 `target_name`，后者直接写着类别名称，两列都要从特征中删除。把逻辑回归的迭代上限设为 200 时，放大实验触发了收敛警告，下面统一提高至 3,000。

```python
from sklearn.svm import SVC
from sklearn.base import clone

d = pd.read_csv(DATA / "iris.csv")
X = d.drop(columns=["target", "target_name"]).to_numpy()
y = d["target"].to_numpy()
tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)
models = [LogisticRegression(max_iter=3000), KNeighborsClassifier(3),
          SVC(kernel="linear"), DecisionTreeClassifier(random_state=42)]
for base in models:
    results = []
    for use_scale in [False, True]:
        pred = []
        for factor in [1, 100]:
            a = X.copy()
            a[:, 0] *= factor
            m = clone(base)
            if use_scale:
                m = make_pipeline(StandardScaler(), m)
            pred.append(m.fit(a[tr], y[tr]).predict(a[te]))
        results.append((int((pred[0] == y[te]).sum()), int((pred[1] == y[te]).sum()),
                        int((pred[0] != pred[1]).sum())))
    print(type(base).__name__, results)
```

每个三元组按“原单位答对数、换单位答对数、同一样本预测发生变化的数量”记录。总共 150 朵，留出 45 朵，每类 15 朵。

| 模型 | 原始输入 | 分别标准化后 |
| --- | --- | --- |
| 逻辑回归 | 42、42、0 | 41、41、0 |
| KNN，$K=3$ | **43、34、12** | 41、41、0 |
| 线性 SVM | 45、45、0 | 41、41、0 |
| 决策树 | 42、42、0 | 41、41、0 |

- **近邻改变最多。** 把一维放大 100 倍，欧氏距离平方里这一项就放大 10,000 倍。改判了 12 朵花，净答对数少了 9。只比两次准确率，看不见哪些样本发生了互相抵消的改变。
- **缩放消除了这次换单位的影响。** 对正倍数 $a$，$(ax-a\mu)/(as)=(x-\mu)/s$。同时标准化也重新分配了原本各列的距离权重，原始 KNN 的 43 朵变为 41 朵。标准化有助于明确尺度，无法保证每次提分。
- **树主要依赖排序。** 正比例变换保持训练点排序。具体库的切分阈值取相邻训练值中点，存在浮点精度、并列和测试点恰落边界等影响。这里原始和标准化后的树分别答对 42 与 41 朵。进一步查到原表从 0 计数的第 106 行。用 `decision_path` 追踪，两棵树都经过节点 6，花瓣宽度原值为 1.7。原始输入转成单精度后约 1.700000048，略大于切分值 1.699999988，走右侧。标准化后约 0.638746142，与该节点阈值相等，走左侧，预测由类别 2 变为 1。
- **本次线性模型没有改判，不表示它们对尺度普遍不敏感。** 正则化、间隔、优化精度都会受影响。只要得分没有跨过决策边界，类别就可能保持不变。若要据此选模型，应把比较移入训练折，保留另一批未看过的数据做最终验证。

<a name="mall"></a>

### 2.6　K-Means，为什么交替两步就能聚类

[客户表](data/kmeans_mall_customers.csv)里有年消费金额和月到店次数，缺少“真实分群”这一列。此时 $K$ 表示希望得到多少个簇。KNN 则给一个待判样本找 $K$ 个已有标签的邻居。两种方法都可能用到欧氏距离，学习目标完全不同。

对已标准化的点 $z_i$，记簇编号为 $c_i$，第 $k$ 个中心为 $\mu_k$。K-Means 最小化簇内平方和，库中称为 `inertia_`。

$$
J=\sum_i\lVert z_i-\mu_{c_i}\rVert_2^2,\qquad
c_i\leftarrow\arg\min_k\lVert z_i-\mu_k\rVert_2^2,\qquad
\mu_k\leftarrow\frac1{|C_k|}\sum_{i\in C_k}z_i.
$$

固定中心时，每个点独立选择最近中心，目标不会增大。固定分配时，对一个非空簇的中心求导得 $2\sum_{i\in C_k}(\mu_k-z_i)=0$，解就是均值。交替更新能降到局部解，多次初始化可以减少对初始中心的依赖。手写时还要处理空簇，不能用零作分母。

**手推一轮。** 只看消费额，四个人分别消费 2、4、10、12 千元，初始中心为 2 和 10。第一次分成 $(2,4)$ 与 $(10,12)$，平方和为 $0+4+0+4=8$。中心移至 3 和 11 后平方和降为 4，再分配成员不变。实际课程有两个特征，先在标准化空间做相同步骤，最后把中心换回原单位解释。

<a name="lab10"></a>

**实验 10　比较不同簇数，再检查换单位是否改变了分组。**

```python
d = pd.read_csv(DATA / "kmeans_mall_customers.csv")
X = d[["年消费金额_千元", "月到店次数"]].to_numpy()
scaler = StandardScaler().fit(X)
z = scaler.transform(X)

def cluster(a, k):
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit(a)

for k in range(2, 6):
    m = cluster(z, k)
    print(k, round(m.inertia_, 3), round(silhouette_score(z, m.labels_), 3))
m = cluster(z, 3)
centers = pd.DataFrame(scaler.inverse_transform(m.cluster_centers_), columns=["消费", "到店"])
centers["人数"] = np.bincount(m.labels_)
print(centers.sort_values("消费").round(2))

changed = X * [1, 100]
for a, b in [(X, changed), (z, StandardScaler().fit_transform(changed))]:
    print(adjusted_rand_score(cluster(a, 3).labels_, cluster(b, 3).labels_))
```

| $K$ | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: |
| 簇内平方和 | 15.830 | 5.663 | 2.802 | 1.752 |
| 平均轮廓系数 | 0.697 | **0.724** | 0.669 | 0.629 |

只按平方和越小越好，会倾向越来越多的簇，极端时每人一簇。对样本 $i$，令 $a_i$ 为与本簇其他点的平均距离，$b_i$ 为到其他各簇的平均距离中的最小值，轮廓系数为 $s_i=(b_i-a_i)/\max(a_i,b_i)$。接近 1 说明簇内较近、与其他簇较远，接近 0 提示边界，负值提示可能分错。单点簇通常记 0。本次在 2 到 5 的候选中，3 簇的平均轮廓系数最高，且容易用原单位描述。

![客户分群结果，横轴为年消费金额，纵轴为每月到店次数，黑叉表示中心](images/customers.png)

*图 3　将中心还原到原单位，按消费水平排序后再命名。簇编号会随初始化改变。*

| 年消费中心（千元） | 月到店中心（次） | 人数 | 可验证的应用假设 |
| ---: | ---: | ---: | --- |
| 3.48 | 2.22 | 9 | 低频客户是否对一次召回活动有增量响应 |
| 9.13 | 6.47 | 15 | 中间组能否通过优惠提高复购，扣除优惠后是否有净收益 |
| 20.08 | 11.88 | 16 | 常客权益能否改善留存，是否只补贴了本会回来的客户 |

这些名称描述当前 40 人。要检验运营价值，可在每簇内部随机留出对照组，比较同一观察窗的增量结果。分群本身没有提供干预效果的证据。

**三个复盘细节**

1. 月到店次数放大 100 倍，原始输入两次分群的调整兰德指数 ARI 约为 0.914，各自标准化后为 1.000。ARI 根据样本对是否同组评价两次划分并校正随机一致性，即使簇号互换也能比较。1 表示分组一致，无法证明分群有业务价值。
2. 画迭代图时，如果逐轮保存中心，却在所有子图中都使用最后一轮的 `labels`，会让读者误以为客户从未换组。若要展示成员迁移，每轮保存 `(model.cluster_centers_.copy(), model.labels_.copy())`，画每一帧时使用对应标签，再对中心做逆变换。
3. 描述当前全体客户时可在这批人上拟合缩放器和中心。若要给下月客户分组，必须冻结训练期缩放器、中心和命名映射。离群点和细长、非凸结构会使平方距离聚类失真。若想研究“先合并谁，再合并谁”，可以尝试层次聚类，比较不同连接准则和树状图切割高度。

### 2.7　拿到一个新任务，先试哪种模型

| 观察到的条件 | 建议先试 | 第一轮要验证的假设 |
| --- | --- | --- |
| 连续目标、需要解释方向和单位 | 均值或中位数基线，加线性回归 | 残差随某个输入是否有明显弯曲，价格等目标是否越界 |
| 有分类标签，需要按概率安排复核 | 逻辑回归 | 折外校准、目标召回率下的复核量是否过大 |
| 类别分界较清晰，重视边界附近样本 | 线性 SVM，再考虑核方法 | 缩放和惩罚强度如何改变错分，核方法是否值得增加计算成本 |
| 低维且相似样本确实具有相似标签 | 标准化后的 KNN | 用真实近邻 ID 解释几条边界样本，并检查查询开销 |
| 表格里存在大量阈值与条件组合 | 浅树，再比较森林或提升树 | 限制叶子样本数后，不同验证折的表现能否更稳定 |
| 只有行为数据，暂时没有目标标签 | K-Means 作为描述性起点 | 换一批样本、一个初始化或一个度量单位，分群含义是否稳定 |

> **第 02 章验收**　把花萼长度改成厘米的 100 倍，先预测每个模型会怎样，再报告变更的样本数。接着将客户簇号 0 和 2 整体互换。若你的分群对照指标因此大幅下降，检查是否直接比较了整数标签。

[回到运行约定](#setup) · [进入第 03 章](#ch03)

---

<a name="ch03"></a>

## 03　特征工程、集成学习与评估陷阱

**[阅读讲义　特征工程、集成学习与评估陷阱](lessons/03.md)**

房价作业告诉我们，结果相同也可能存在处理次序问题。近邻图告诉我们，票数相同也可能找错人。接下来把这些问题放进一次完整的模型开发流程，先规定哪些数据可以用于做决定，再讨论如何提高分数。

<a name="pipeline"></a>

### 3.1　切分方式取决于将来要预测谁

训练前，先写一句可检验的任务说明。例如“在模拟考结束后，用当时记录的分数和累计复习时长，预测未见过的学生是否通过期末考试”。这句话限定了特征、时间、标签和拆分单位。

| 要模拟的未来 | 推荐验证方式 | 随机拆行可能遗漏的问题 |
| --- | --- | --- |
| 同分布的新花朵、新学生，每个实体一行 | 随机拆分，分类时可分层 | 少数类在小验证集里消失 |
| 同一学生多场练习，要服务全新学生 | 按学号分组，如 `GroupKFold` | 同一个人出现在两边，模型容易记住个人特点 |
| 去新区域或新电站使用 | 按区域或站点留出 | 相邻位置和同站特征相似 |
| 已有站点预测下一时段 | 按时间前推，按预测跨度设置间隔 | 未来均值、未来实测、重叠标签期进入训练 |

**训练集**用于学参数。**验证集或内层交叉验证**用于选特征、超参数、早停轮数和阈值。**最终测试集**用于方案冻结后估计表现。反复根据测试分数修改方案后，这批数据已经承担了验证集的角色。本篇的数据量适合演示，本文反复复用同一划分是为了教学对照，真实交付应另留独立验收数据。

一项操作应该放在哪一边，可以问“拿走测试数据后，训练出的这一步会不会变”。固定单位转换、解析日期、校验分数范围通常不变。中位数、最小最大值、类别词表、PCA 主轴、筛选出的特征、采样比例和最佳轮数均可能变。即使没有读取测试标签，也可能提前利用了测试特征的分布。

### 3.2　把特征处理放进每一次训练

#### 按特征含义选择变换

| 输入和任务 | 可用处理 | 需要保存或检查什么 |
| --- | --- | --- |
| 员工工资、考试分数、花瓣长度 | 训练中位数填补，必要时保留缺失指示，按列标准化 | 统计量、单位、常量列、缺失率 |
| 部门、城市等无序类别 | 类别填补后独热编码，如 `OneHotEncoder(handle_unknown="ignore")` | 未见类别如何编码，未知占比是否上升 |
| 具有顺序的等级 | 只有顺序有意义时做有序编码 | 编号的数值差是否真代表等距 |
| 年消费、到店次数 | 可构造次均消费等比值，量纲先统一 | 年消费和月频次不能直接相除就叫客单价，需同一时间窗的真实交易笔数 |
| 站点时间、历史功率 | 日历、滞后、滚动统计 | 是否在发出预测时已知，缺测会否让时间错位 |

标准化 $z=(x-\mu_{\rm train})/s_{\rm train}$ 以训练标准差为单位。最小最大缩放 $u=(x-m_{\rm train})/(M_{\rm train}-m_{\rm train})$ 把非恒定训练列映射至 $[0,1]$。若训练时最低 20、最高 80，新值 95 得到 1.25，这个结果可以是分布变化的信号。为“修正”这个数去重新拟合测试集，会让新旧坐标失去可比性。两种变换都不会自动把偏态数据变成正态。

类别多、维度高时有三类特征选择方法。**过滤法**按相关性、方差、F 检验等独立筛列，快但可能丢掉单独无效、组合有用的特征。**包装法**如递归特征消除，反复训练后比较子集，成本较高。**嵌入法**在训练中通过 L1 或树分裂选择变量。若用 PCA，先对训练矩阵中心化，找方差最大的正交方向，再把新数据投影到同一组方向上。PCA 得到的是原列组合，高方差方向不一定最利于识别少数类。

#### 一次搜索中同时决定“保留几列”和“看几名邻居”

<a name="lab11"></a>

**实验 11　用交叉验证改进实验 08 的 $K$ 选择过程。** 仍是 28 人开发、12 人留出。用四折分层验证只在 28 人中选择，特征筛选使用标签，必须在每一折里重新做。这里没有缺失值，保留填补器是为了展示换数据后统计量应在哪里学习。

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

d = pd.read_csv(DATA / "knn_student_pass.csv")
cols = ["复习时长_小时", "模拟考分数"]
X, y = d[cols], d["是否通过"]
xt, xv, yt, yv = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
prep = ColumnTransformer([("num", num, cols)], remainder="drop")
pipe = Pipeline([("prep", prep), ("select", SelectKBest(f_classif)), ("knn", KNeighborsClassifier())])
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
search = GridSearchCV(pipe, {"select__k": [1, 2], "knn__n_neighbors": [1, 3, 5, 7]},
                      scoring="accuracy", cv=cv, refit=True)
search.fit(xt, yt)
j = search.best_index_
print(search.best_params_, search.best_score_, search.cv_results_["std_test_score"][j])
print(search.best_estimator_["select"].get_support(), search.score(xv, yv))
```

读这段实现时，可以顺着其中一折走一遍。

1. 28 人里 21 人用于本折训练，7 人用于本折验证。`ColumnTransformer` 明确允许参与建模的两列。若加入类别分支，则在同一对象里分别做类别填补和独热编码。
2. 只在这 21 人上拟合中位数、均值、标准差。`SelectKBest(f_classif)` 比较每列的类间与类内变化，按得分留下 1 列或 2 列。`select__k` 决定列数，`knn__n_neighbors` 决定邻居数，二者没有必须相等的关系。
3. 对 7 人只调用已拟合的变换，再预测。共 8 组参数、每组 4 次验证。`refit=True` 会将胜出配置在全部 28 人上重新拟合，然后才对那 12 人打分。

本次前五组配置的折均准确率并列 1.00，搜索按候选顺序返回 1 个邻居、保留复习时长一列。留出集为 11/12。原本固定 5 邻居、保留两列也得到 11/12。**并列结果不能支持“1 邻居最优”或“模拟考分数没有用”的结论。** 这里的训练集小、两列高度相关，最好用新班级再测。四折分数的标准差描述这次切分的波动，不能当作四份独立实验给出置信保证。

<a name="bias"></a>

### 3.3　偏差、方差与正则化，从多项式作业看过拟合

按 $y=2x^2-5x+3+\epsilon$ 造数，噪声标准差为 5。依次拟合 1、2、5、10 次多项式，再对同一批点作图。将 $x$ 展开为 $(x,x^2,\ldots,x^p)$ 后，预测对 $x$ 可弯曲，对参数仍是线性的。单看训练曲线，高阶模型更容易追着每一个点走。

设数据生成关系为 $y=f(x)+\epsilon$，噪声条件均值为 0，测试噪声独立于训练集 $D$。在同一个 $x$ 处反复重抽训练集，平方误差的期望可以拆成

$$
\mathbb E_{D,\epsilon}[(y-\hat f_D(x))^2]
=\underbrace{(f(x)-\mathbb E_D\hat f_D(x))^2}_{\text{bias}^2}
+\underbrace{\mathbb E_D[(\hat f_D(x)-\mathbb E_D\hat f_D(x))^2]}_{\text{variance}}
+\underbrace{\operatorname{Var}(\epsilon\mid x)}_{\text{noise}}.
$$

推导只需在误差里加减平均预测 $\mathbb E_D\hat f_D(x)$。展开平方后，中心化的波动和零均值噪声使交叉项期望为零。直线无法表达二次弯曲，偏差通常大。高阶曲线随训练样本明显变化，方差可能大。传感器误差、未观察到的因素等会形成现有输入下难以消除的噪声。单次训练与验证的差距只是诊断线索，不能直接把它当作公式中的方差。

<a name="lab12"></a>

**实验 12　使用上面的生成公式，给每种阶数使用同一组五折。**

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import KFold, cross_validate

x = np.linspace(0, 10, 100)
y = 2*x*x - 5*x + 3 + np.random.RandomState(42).normal(0, 5, 100)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
for degree in [1, 2, 5, 10]:
    model = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False),
                          LinearRegression())
    r = cross_validate(model, x[:, None], y, cv=cv, return_train_score=True,
                       scoring="neg_root_mean_squared_error")
    print(degree, -r["train_score"].mean(), -r["test_score"].mean(), r["test_score"].std())
```

| 次数 | 训练 RMSE 折均值 | 验证 RMSE 折均值 | 验证折标准差 |
| ---: | ---: | ---: | ---: |
| 1 | 16.073 | 16.470 | 1.636 |
| 2 | 4.485 | 4.546 | 0.879 |
| 5 | 4.332 | 4.535 | 0.950 |
| 10 | 4.214 | 4.746 | 0.837 |

一次升二次，训练与验证同时明显改善，说明直线漏掉了曲率。二次升五次，验证均值改善约 0.011，远小于此处各折波动。十次的训练误差继续下降，验证均值上升。已知生成机制且更看重简洁时，可选二次。若目标是向 $x>10$ 外推，随机折没有模拟外推，应另用区间留出。`cross_validate` 返回的 `test_score` 指本折验证分，负号源于评分器统一按“越大越好”排序。

#### 怎样限制模型复杂度

线性模型可在损失后加惩罚。下面采用统一的讲解记号，截距不罚，各库对样本数和超参数的缩放约定可能不同。

$$
J(w,b)=\frac{1}{2n}\lVert y-Xw-b\mathbf 1\rVert_2^2
+\lambda_1\sum_j |w_j|+\frac{\lambda_2}{2}\sum_j w_j^2.
$$

- **L2 / Ridge** 增加梯度 $\lambda_2 w$，大系数受到更强收缩。两个输入高度相关时有助于稳定系数。若 $X$ 和 $y$ 已中心化，纯 L2 使正规方程左侧多出 $n\lambda_2 I$，减轻接近奇异的问题。
- **L1 / Lasso** 在零点处有折角。若某一维数据损失在零处的梯度绝对值不超过 $\lambda_1$，零可以满足该维最优性条件，所以能得到精确的零系数。高度相关的列中只留一列时，换一批数据可能改选另一列。
- **先缩放再比较惩罚。** 若把一列乘 100，想保持同一预测可以把其系数除以 100，L2 惩罚就变成原来的万分之一。通常应在折内缩放，再调强度。树模型则常用最大深度、最小叶样本数和剪枝控制复杂度。

实际诊断还要看指标尺度、样本量和任务分布。训练和验证都差，先检查特征、目标和模型容量。训练好而验证差，检查过拟合、分布差异和分组拆分。两者都异乎寻常地好，先排查重复样本、目标副本和未来字段。

<a name="trees"></a>

### 3.4　决策树，一次分裂到底值多少

用“是否打网球”的 14 条记录演示。先数出 9 个“是”、5 个“否”。按天气分组，晴天为 2 是 3 否，阴天为 4 是 0 否，雨天为 3 是 2 否。三种算法都希望子节点类别更集中，计算方式有所区别。

#### ID3 用信息增益

若节点 $S$ 中类别 $k$ 占比为 $p_k$，约定 $0\log 0=0$。熵为 $H(S)=-\sum_k p_k\log_2p_k$。全是一类时熵为零，二分类各半时为 1 比特。按属性 $A$ 划出若干子集，记 $q_v=|S_v|/|S|$，则

$$
IG(S,A)=H(S)-\sum_v q_v H(S_v).
$$

根节点熵约 0.940。晴、雨各约 0.971，阴天为 0。因此分裂后的条件熵为 $(5\times0.971+4\times0+5\times0.971)/14\approx0.694$，增益约 0.247。每个分支要按样本数加权。若引入唯一编号，每个叶子只有一条记录，训练熵会直接归零，面对新编号却无法复用。这是信息增益偏爱高基数属性的典型例子。

#### C4.5 用增益率抑制碎片化

$$
SI(A)=-\sum_v q_v\log_2q_v,\qquad
GR(S,A)=\frac{IG(S,A)}{SI(A)}.
$$

天气的分支比例为 $5/14,4/14,5/14$，分裂信息约 1.577，增益率约 0.156。湿度分成两个各 7 人的分支，分裂信息为 1，增益率约 0.152。两者差距已经很小。若所有记录只有一种取值，分母为零，应跳过该划分。为防极小分母放大微小收益，经典 C4.5 还会先考虑信息增益是否足够，再在候选中比较增益率。

#### CART 逐次比较二叉切分

分类常用基尼不纯度 $G(S)=1-\sum_k p_k^2$。对于一个候选二分，

$$
\Delta G=G(S)-\frac{|L|}{|S|}G(L)-\frac{|R|}{|S|}G(R).
$$

如果把晴、阴、雨三个分支同时代入，算得下降约 0.116。这个数可用于理解加权不纯度。**若要复现 CART 的一个节点，需把天气改成二分候选。** 以“阴天与其余天气”为例，左侧 4 是 0 否，右侧 5 是 5 否。下降量为

$$
\left[1-(9/14)^2-(5/14)^2\right]-\frac4{14}\times0-\frac{10}{14}\times0.5
\approx0.1020.
$$

同样二分湿度，高湿 3 是 4 否，正常 6 是 1 否，下降约 0.0918。若在库中把晴、阴、雨随手编码成 0、1、2，按数值阈值切一次无法单独取出中间的“阴”。独热编码后可用“是否阴天”这一列测试。仅将 `criterion` 改成 `"entropy"` 也不会把一个二叉树实现变成完整的 ID3 或 C4.5。

回归树的叶子若用常数 $c$ 预测，最小化 $\sum_{i\in S}(y_i-c)^2$ 给出 $c=\bar y_S$。在 $[2,4,10,12]$ 上，一个叶子预测 7，平方和为 68。若某特征能将前两项和后两项分开，两叶分别预测 3 和 11，平方和降到 4。这里与 K-Means 都出现均值，不过回归树根据输入阈值划分、优化目标值误差，K-Means 则直接优化输入空间的距离。

### 3.5　从一棵树到森林，再到逐轮提升

#### 随机森林如何利用差异

从训练集有放回抽样，每棵树在各节点只比较部分候选特征。分类时可平均各树的类别概率，回归时平均各树的数值预测。多棵树可以独立训练。假设每棵树在同一点的预测方差为 $\sigma^2$，两两相关系数相同为 $\rho$，则 $B$ 棵树的平均预测方差是

$$
\operatorname{Var}\left(\frac1B\sum_{b=1}^B T_b\right)
=\frac{B\sigma^2+B(B-1)\rho\sigma^2}{B^2}
=\sigma^2\left(\rho+\frac{1-\rho}{B}\right).
$$

例如 $\rho=0.5$，100 棵树的方差仍是单棵的 50.5%。因此除了增加树的数量，还要关心树之间的相关性。袋外样本可以提供内部检查，但若同一客户跨行或数据带时间依赖，袋外估计无法代替分组或时间验证。

#### GBDT 每轮该学什么

先用一个常数 $F_0$ 起步。第 $m$ 轮对当前预测求损失的负梯度，训练一棵小回归树 $h_m$ 逼近这个方向，再用学习率 $\eta$ 更新。

$$
r_{im}=-\left.\frac{\partial \ell(y_i,F)}{\partial F}\right|_{F=F_{m-1}(x_i)},\qquad
F_m(x)=F_{m-1}(x)+\eta h_m(x).
$$

平方损失取 $\ell=(y-F)^2/2$ 时，负梯度就是残差。仍用 $[2,4,10,12]$，初始均值 7，残差为 $[-5,-3,3,5]$。假设一棵树能分出前后两组，叶子分别输出 −4 和 +4。取 $\eta=0.25$，新预测是 $[6,6,8,8]$，平方和从 68 降到 40。下一轮要用更新后的预测重新求残差。二分类交叉熵若对原始得分求导，负梯度为 $y-p$，此时树在修正得分，需通过 Sigmoid 才得到概率。

#### XGBoost 怎样给一次切分定价

针对二阶可导损失，用当前预测处的一阶、二阶导数 $g_i,h_i$ 做局部近似。设一个叶子内 $G=\sum g_i$、$H=\sum h_i$，加 L2 叶权惩罚 $\lambda w^2/2$，先忽略 L1 和其他约束。该叶子与权重有关的目标为 $Gw+(H+\lambda)w^2/2$，求导即得

$$
w^*=-\frac{G}{H+\lambda},\qquad
\mathrm{Gain}=\frac12\left(
\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}
-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right)-\gamma.
$$

沿用上例平方损失，左右两组梯度和为 8 与 −8，二阶导数和各为 2。若 $\lambda=2$，叶值从 −4、+4 收缩到 −2、+2。分裂收益为 $16-\gamma$。$\gamma$ 代表多开叶子的代价，收益不足就不值得分。学习率再控制这一轮实际走多远。这个简化推导解释了为什么树深、叶内最小权重、学习率、轮数和正则参数需要一起看。

<a name="lab13"></a>

**实验 13　回到房价作业，只用原来 80% 的开发数据做三折比较。** 用 scikit-learn 的两种集成实现验证思路。后面的实战案例另行讨论 LightGBM 和 XGBoost。

```python
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold, cross_val_score

d = pd.read_csv(DATA / "california_housing.csv")
xt, _, yt, _ = train_test_split(d.drop(columns="PRICE"), d.PRICE, test_size=0.2, random_state=42)
cv = KFold(n_splits=3, shuffle=True, random_state=42)
models = [LinearRegression(), DecisionTreeRegressor(random_state=42),
          RandomForestRegressor(n_estimators=50, max_features=0.7,
                                min_samples_leaf=3, random_state=42, n_jobs=1),
          GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                    learning_rate=0.1, random_state=42)]
for m in models:
    scores = -cross_val_score(m, xt, yt, cv=cv, scoring="neg_root_mean_squared_error")
    print(type(m).__name__, scores.round(4), scores.mean(), scores.std())
```

| 模型 | 三个验证折的 RMSE | 均值 | 折间标准差 |
| --- | --- | ---: | ---: |
| 线性回归 | 0.7282、0.7096、0.7248 | 0.7209 | 0.0081 |
| 未限制深度的单树 | 0.6990、0.7432、0.7419 | 0.7280 | 0.0205 |
| 50 棵随机森林 | 0.5132、0.5077、0.5228 | 0.5146 | 0.0063 |
| 100 轮梯度提升 | 0.5360、0.5227、0.5401 | 0.5329 | 0.0074 |

同一切分下，单树的折间波动较大，森林和提升树都有明显改善。这里同时改变了模型族和超参数，不能把全部收益归于某一个参数。折间标准差也不同于前面推导的“同一点重抽训练集时的预测方差”。如果任务变成预测新地区，应将四个模型一起改用相同的空间分组。表中的均值是各折 RMSE 的算术平均，不要和实验 07 的单次留出误差混排。

<a name="metrics"></a>

### 3.6　把分类指标还原成四个格子

先手算一题。200 个样本，实际正类 120、负类 80，模型各预测了 100 个正类和负类，其中命中 85 个正类。先从预测标签还原四项计数，然后再看预测分数。

| 真实情况在行，模型预测在列 | 预测负类 | 预测正类 | 合计 |
| --- | ---: | ---: | ---: |
| 真实负类 | TN = 65 | FP = 15 | 80 |
| 真实正类 | FN = 35 | TP = 85 | 120 |
| 合计 | 100 | 100 | 200 |

$$
\begin{aligned}
\mathrm{Accuracy}&=\frac{TP+TN}{TP+TN+FP+FN}=\frac{150}{200}=75\%,\\
P=\mathrm{Precision}&=\frac{TP}{TP+FP}=\frac{85}{100}=85\%,\\
R=\mathrm{Recall}&=\frac{TP}{TP+FN}=\frac{85}{120}\approx70.83\%,\\
F_1&=\frac{2PR}{P+R}=\frac{2TP}{2TP+FP+FN}=\frac{170}{220}\approx77.27\%.
\end{aligned}
$$

查精确率时沿预测正类那一列往下看，回答“交给我复核的有多少是真的”。查召回率时沿真实正类那一行往右看，回答“真正需要发现的有多少找到了”。误报率 $\mathrm{FPR}=FP/(FP+TN)=15/80=18.75\%$，分母换成了所有真实负类。它与 $1-P=15/100$ 代表两件不同的事。

多分类可先把每一类轮流当正类。宏平均对各类的指标直接等权，关注小类表现。加权平均以各类真实样本量为权重。微平均先合并各类的 TP、FP、FN 再算指标。单标签多分类且包含全部类别时，每次错分贡献一个 FP 和一个 FN，所以微平均 F1 等于准确率。宏平均 F1 应先按类算 F1 再平均。

#### 分数、排序、概率与决策要分开验证

- **ROC 曲线**横轴为 FPR，纵轴为召回率。ROC-AUC 可理解为随机抽一正一负，正样本分数更高的概率，加上同分概率的一半。它描述排序，单凭 AUC 推不出在某个阈值要处理多少告警。
- **PR 曲线**在不同阈值下比较精确率和召回率。平均精确率 $\mathrm{AP}=\sum_k(R_k-R_{k-1})P_k$ 可按召回率递增的阶梯理解。少数类稀缺时，应与当批正例占比一起读。AP 与对 PR 曲线直接做梯形积分的结果可能不同。
- **校准**回答“打分约 0.8 的一批样本，实际有多少是正类”。可分箱比较平均预测与实际正例率，并同时报每箱人数。Brier 分数为 $\sum_i(p_i-y_i)^2/n$，越低越好。严格递增变换可以保持排序，却改变概率和固定阈值下的决策。
- **决策**还要考虑误报、漏报、处理能力。若只能复核 50 条，直接统计前 50 条的命中数和覆盖率。若按概率定价，先检查分数是否校准。仅留离散标签会丢掉完整的阈值扫描信息。

<a name="threshold"></a>

### 3.7　不平衡作业，94% 的准确率可以漏掉全部正例

用 `make_classification` 生成练习数据时，设置了 `weights=[0.95, 0.05]`。实际统计[不平衡分类表](data/imbalanced_dataset.csv)得到 **940 负、60 正**。生成参数是目标配比，标签扰动等会影响最后计数，报表要读取实际标签。

若全部预测为负，准确率 $940/1000=94\%$，正类召回率 $0/60=0$，没有任何预测正例，精确率分母为零。可以按统一约定输出 0 并注明，不能把这个 0 解释成已复核一批告警且全部错报。用 7∶3 分层、种子 42、默认逻辑回归复算，在 300 条留出数据上得到 TN 282、FP 0、FN 6、TP 12。准确率 98%，仍漏了三分之一的正例。

#### 从成本推出阈值

下面是教学假设。误报一条成本 $C_{FP}=1$，漏报一条成本 $C_{FN}=10$，正确判断的增量成本为零。设 $p$ 是目标人群中已校准的正类概率。判正的条件期望成本为 $C_{FP}(1-p)$，判负为 $C_{FN}p$。前者不大于后者时应判正，于是

$$
p\ge\frac{C_{FP}}{C_{FP}+C_{FN}}=\frac1{11}\approx0.0909,\qquad
\mathrm{Cost}=FP+10FN.
$$

例如 $p=0.20$ 时，判正期望成本为 0.8，判负为 2，若采用 0.5 的阈值会选代价更高的动作。若概率未校准、成本随样本变化或人力有限，理论阈值的条件就会改变。还可以在训练数据的折外预测上直接比较候选阈值。

<a name="lab14"></a>

**实验 14　先用训练集折外分数定阈值，再看留出结果。** 与上面的单次划分相比增加折内标准化。每个开发样本的分数都来自没有拿它训练的那一折。候选中加入正无穷表示不报任何一条，若总成本相同就取较高阈值以减少复核量。`[:, 1]` 在这里对应类别顺序 `[0,1]` 中的正类。

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score

d = pd.read_csv(DATA / "imbalanced_dataset.csv")
X, y = d.drop(columns="target"), d["target"].astype(int)
xt, xv, yt, yv = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
oof = cross_val_predict(model, xt, yt, cv=cv, method="predict_proba")[:, 1]

def evaluate(y_true, prob, threshold):
    tn, fp, fn, tp = confusion_matrix(y_true, prob >= threshold, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp), int(fp + 10*fn)

grid = np.r_[np.unique(oof), np.inf]
best = min(grid, key=lambda t: (evaluate(yt, oof, t)[-1], -t))
print(best, evaluate(yt, oof, best), evaluate(yt, oof, 0.5))
prob = model.fit(xt, yt).predict_proba(xv)[:, 1]
for t in [np.inf, 0.5, 1/11, best]:
    print(t, evaluate(yv, prob, t))
print(roc_auc_score(yv, prob), average_precision_score(yv, prob))
```

700 条开发样本中有 42 个正例。折外分数按 0.5 切分，漏 11 个、误报 0 个，成本 110。折外最小成本出现在约 0.04347，漏 2 个、误报 71 个，成本为 91。保留程序中的原始阈值精度再复算，展示值四舍五入可能使刚好落线的样本换边。

| 300 条留出数据上的预先约定方案 | TN | FP | FN | TP | 需复核 | 精确率 | 召回率 | 总成本 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部判负 | 282 | 0 | 18 | 0 | 0 | 未定义 | 0% | 180 |
| 默认 0.5 | 282 | 0 | 6 | 12 | 12 | 100% | 66.67% | 60 |
| 成本公式 $1/11$ | 270 | 12 | 3 | 15 | 27 | 55.56% | 83.33% | 42 |
| 折外选定约 0.04347 | 257 | 25 | 3 | 15 | 40 | 37.50% | 83.33% | 55 |

同一组概率得到 ROC-AUC 约 0.9303、AP 约 0.8591。把阈值从 0.5 调到折外选择值，少漏 3 例，节省 30 个成本单位，多出 25 次误报，净省 5。再看理论阈值，本次与折外方案同样抓到 15 个正例，少复核 13 条。**这次留出集上理论方案的成本更低，只说明折外最优点也有抽样误差。** 不能事后改称用这 300 条选出的最低成本是独立测试性能。若据此换方案，需在新留出数据上验收。

本次测试只有 18 个正例，多漏一个，召回率就下降约 5.56 个百分点。更稳妥的做法是报告各折计数、阈值附近的成本变化和复核上限。类别加权改变训练损失，过采样改变训练分布，调阈值改变预测动作。三者可以分别实验，过采样或合成样本必须只发生在训练折，验证与测试保留真实比例。加权或重采样后尤其要重查概率校准。

<a name="projects"></a>

### 3.8　实战回查一，信用卡风控从输入到预测文件

从模拟练习切换到一个历史项目。原始样本共 284,807 笔交易，其中正例 492 笔，约占 0.173%。这个比例远低于上一节的 6%。下面分别检查训练流程、推理接口和留出集上的告警量。

| 项目环节 | 这份实现做了什么 | 交付前怎样验证 |
| --- | --- | --- |
| 预处理 | 分层拆分，训练集 `fit_transform`，测试集 `transform`，保存列顺序和缩放器 | 收到原始一行后能按相同顺序变成同一向量。若重新划出验证集，应从原始训练数据开始重新拟合 |
| 训练与早停 | `is_unbalance=True`，AUC 早停，最多 500 轮，50 轮未改善则停止。训练入口把 `X_test, y_test` 传入验证位置 | 将训练、早停验证、最终测试分开。测试标签已参与轮数选择时，原报告的 AUC 缺少独立验收意义 |
| 推理接口 | 校验缺列、按列重排、缩放，再读模型输出，以 0.5 生成标签 | 训练期处理过的 Parquet 不可直接当作原始请求再次缩放。先核实输出名称、维度、正类位置，避免将首个标签输出当概率 |

用一个数就能看清重复缩放。设训练均值 100、标准差 20，原始值 140 应变成 2。客户端先传 2，服务再按原规则处理，就变成 −4.9。对树模型而言，训练阶段未必需要缩放，但已在缩放后坐标上学到阈值的树，部署时必须继续使用相同坐标。建议把一条原始输入、预处理后的向量、模型分数和最终标签一起留作回归测试。

<a name="lab15"></a>

**实验 15　从四个汇总计数复算指标。** 历史项目把测试真值和预测标签写在两张表中。核算时已检查两边 30 个特征的列名、顺序和逐元素取值，并核实特征相同的重复记录没有矛盾标签。仅凭行数相等，无法证明两张表对齐。实际项目应保留稳定流水号、数据版本和模型版本。下面用四种真值与预测组合的出现次数作为权重，复算指标，读者无需接触逐笔交易。

```python
# 每行依次为真实标签、预测标签、出现次数
cells = np.array([[0, 0, 55258], [0, 1, 1606], [1, 0, 9], [1, 1, 89]])
cm = confusion_matrix(cells[:, 0], cells[:, 1], labels=[0, 1],
                      sample_weight=cells[:, 2])
tn, fp, fn, tp = cm.ravel()
assert cm.sum() == 56962 and fn + tp == 98
print(cm)
print("准确率、精确率、召回率、F1")
print((tp + tn)/cm.sum(), tp/(tp+fp), tp/(tp+fn), 2*tp/(2*tp+fp+fn))
print("需复核笔数", tp+fp, "每命中一例需复核", (tp+fp)/tp)
```

把 1 当作需要复核的正类，得到下表。

| 真实情况 | 未报 | 报警 | 合计 |
| --- | ---: | ---: | ---: |
| 正常 | 55,258 | 1,606 | 56,864 |
| 正例 | 9 | 89 | 98 |
| 合计 | 55,267 | 1,695 | 56,962 |

- **覆盖**　98 个正例抓到 89 个，召回率 90.82%，漏掉 9 个。
- **负担**　1,695 条告警中只有 89 条是真正例，精确率 5.25%，平均复核约 19 条才对应 1 个真正例。误报率 $1606/56864\approx2.82\%$，基数大使误报绝对量可观。
- **对照**　准确率 97.16%，F1 约 9.93%。全判正常能达到约 99.83% 的准确率，但一个正例也找不到。要比较方案得先确认复核容量、漏报损失以及哪类错误更难承受，不能直接套用上节的 1∶10 假设。

这些汇总计数支持复算当前决策点的指标。离散标签无法还原连续分数、完整 ROC/PR 曲线或其他阈值的表现。若要独立验证模型，还需要训练版本、评分字段和未参与选型的测试集。做部署验收时，可将同一批原始样本分别送入离线模型和接口，逐层比对特征、正类分数、阈值和标签。

<a name="time"></a>

### 3.9　实战回查二，时间序列的“上一行”到底是哪一刻

光伏发电预测把前面学到的分组、填补、特征工程、提升树和评估放在了同一条流程里。复盘它时，先画出三个时点，**信息实际到达、发出预测、目标发生**。可用于预测的信息最晚必须在发出预测的时刻已经到达。

#### 第一处，按时间切分之前，哪里学到了未来

一个容易忽略的顺序问题是，先按 `station_id, hour` 计算组内均值填天气缺失，然后才按 2024-12-01 划分。若一个站过去同一小时观测为 10、20，未来为 90，训练期某个空值在全表会被填成 40，只用过去则为 15。就算模型训练时没传测试标签，训练特征已经发生变化。

改法是每个时间折先取历史训练段，在历史上计算“站点 × 小时”的统计表，再按键关联验证段和测试段。未见组合可按训练期站点均值、全局均值逐层回退，另记回退标志。若严格模拟逐时在线更新，统计表也要按预测时刻向前滚动。预测未来天气要保存当时发布的预报版本，回填之后才知道的实测天气会高估可用信息。

#### 第二处，滞后几行和滞后多少分钟有条件地等价

先按时间排序、按站点分组，对功率和辐射使用 `shift`，滚动前先 `shift(1)`。当每站正好 15 分钟一条且没有缺口，1、4、24、96 行分别对应 15 分钟、1 小时、6 小时、24 小时。假设目标时刻为 $t$，只用过去 $w$ 条完整观测，可写成

$$
\bar x_{t,w}=\frac1w\sum_{j=1}^w x_{t-j}.
$$

设置 `min_periods=1` 允许窗口未满就输出均值，此时分母是窗口内实际可用条数。最好同时记录观测数。若在时刻 $t-h$ 就要预报 $t$，且只能拿到截至 $t-h$ 的实测，则窗口最靠近目标的一项只能到 $x_{t-h}$。一次性发出未来一天的预测时，后半天不能把当天尚未发生的实测功率当作已知滞后。

<a name="lab16"></a>

**实验 16　用两个站点的五行反例检查缺测。** 把过去记录的时间加 15 分钟，用目标时间和站点精确连接，便能查到严格的前 15 分钟值。

```python
d = pd.DataFrame({"站": ["A", "A", "A", "B", "B"],
                  "时刻": pd.to_datetime(["2024-11-30 23:30", "2024-11-30 23:45",
                                       "2024-12-01 00:15", "2024-11-30 23:45",
                                       "2024-12-01 00:00"]),
                  "功率": [2., 4., 8., 100., 120.]})
d = d.sort_values(["站", "时刻"])
assert not d.duplicated(["站", "时刻"]).any()
d["上一行"] = d.groupby("站")["功率"].shift(1)
past = d[["站", "时刻", "功率"]].rename(columns={"功率": "前15分钟"})
past["时刻"] = past["时刻"] + pd.Timedelta(minutes=15)
out = d.merge(past, on=["站", "时刻"], how="left", validate="one_to_one")
print(out)
assert pd.isna(out.loc[out["功率"].eq(8), "前15分钟"]).all()
```

A 站 00:15 的上一行是 23:45，值为 4，中间缺了 00:00。按时间取前 15 分钟应得到空值。B 站 00:00 的前 15 分钟有 100，不能从 A 站借数据。若要使用 `rolling(4)` 表示一小时，先为每站建立完整时间网格，或显式使用按时间的窗口并排除当前点。缺测是否填补要由当时能够获得的信息决定。

再看一个序列分类例子。先按原始时间段拟合 `MinMaxScaler`，再转换全体数据。如果使用 Python 切片，窗口 `features[i-60:i]` 的最后一行是 $i-1$，标签 `labels[i]` 使用 $i+1$ 行的变化量。按行位置看，两者隔了两步。若题意为“用截至当天的信息预测下一天”，应把输入截止行与标签行配成相邻两行，丢弃没有未来真值的末行，避免将补上的默认类别计入评估。构窗前后样本数变化，建议直接按目标日期划分，并核查每个集合第一条和最后一条的时间。

#### 第三处，评分的分母和入选条件

这个光伏案例使用 `XGBRegressor`、平方误差目标、100 棵树、深度 5、行列抽样各 0.8。某次训练只传入了 `eval_set`，没有显式配置早停轮数或回调。评估记录和“依据验证分数停止训练”要分别核实。

项目的日评分先按站点和日期分组，只取小时字段 6 至 19 的记录。因此在 15 分钟网格上，19:45 也被纳入。不满 40 条的站日跳过。若装机容量 $C_i>0$，日内共有 $m$ 条入选观测，代码等价于

$$
S_{\rm day}=1-\sqrt{\frac1m\sum_{i=1}^{m}
\left(\frac{\hat y_i-y_i}{\max(y_i,0.2C_i)}\right)^2}.
$$

装机容量 100 时，真实功率 5、预测 9，分母取 20，相对误差为 0.2。若真实 50、预测 54，同样差 4，分母取 50，相对误差为 0.08。低功率设分母下限能防止接近零时相对误差过大。这个评分可以为负，与分类准确率的取值范围不同。

每个站点先求有效日的均值，没有有效日就返回 0。省级汇总又只平均正分站点。若三站得分为 0.9、0.6、−0.3，正分均值为 0.75，全体三站均值为 0.40。报告应并列写出总数、成功评分数、无有效日数、非正分数、全体可评分站点均值和正分站点均值。还要将无有效日与真实零分分开，正分列表为空时跳过最大值、最小值计算。

> **第 03 章验收**　选一个模型文件，倒查训练数据截止时间、统计量的拟合集合、筛选特征使用的标签、早停数据、阈值来源和指标分母。只要有一步说不清楚，就标明待核查项，避免把开发阶段数字当成独立验收结论。

---

<a name="review"></a>

## 复做与验收

<a name="questions"></a>

### 六道复盘题

先遮住右栏，自己写下预测、分母或失败原因，再运行相应实验。

| 回到原题再改一个条件 | 核对答案 |
| --- | --- |
| 1．[成绩录入](#scores)中，120 分经核实应为 100 分。缺考仍保留，两种通过比例如何变化 | 有效 5 人，总分 330，均分 66。有效成绩及格率为 4/5，名册已确认通过比例为 4/6 |
| 2．[房价作业](#house)去掉截距后，标准化前后是否仍然必然相同 | 不能保证。中心平移引入的常数项无法自由吸收，过原点的约束会改变允许的直线 |
| 3．[近邻演示](#knn)留出集中的 S023 被错判。再加上它的真实标签重新拟合，能否用改判结果证明泛化提升 | 不能。它已经成为训练样本。应先在开发折中试相同的改法，再到没参与选择的新样本上检查 |
| 4．[客户分群](#mall)的平方和从 5.663 降至 2.802，为什么仍可保留三簇 | 多一个中心本来就容易降低平方和。四簇轮廓系数更低，还要看拆出的群体能否稳定复现及支持差异化措施 |
| 5．[不平衡作业](#threshold)的 300 条留出数据若最多只能复核 30 条，表中哪些方案满足约束 | 全判负、0.5 和 1/11 分别产生 0、12、27 条。折外阈值产生 40 条，超出容量。下次应在验证阶段纳入容量限制 |
| 6．[光伏预测](#time)每日零点一次预测全天，下午两点的 `power_lag_1` 能否用当天 13:45 实测 | 不能，零点尚未观测到。可研究前一天同刻、发布时已知的天气预报或递推预测，并用相同的预测方式回测 |

<a name="checklist"></a>

### 一份模型作业交付前的检查表

| 检查项 | 最少要能拿出的证据 |
| --- | --- |
| 样本与目标 | 一个完整样本，主键、单位、预测时点、目标窗口，能说明哪个字段在何时可用 |
| 数据质量 | 清洗前后行数、实体数、冲突数、缺失数，至少一条处理前后的对照 |
| 训练边界 | 划分依据、随机种子或时间界限，同一实体或未来信息是否跨集合，预处理在哪些行拟合 |
| 对照实验 | 同一批样本上的简单基线、候选模型、指标及折间波动，注明同时改变了哪些条件 |
| 错误解释 | 回归给分组残差和极端点，分类给混淆矩阵与阈值依据，聚类给原单位中心和稳定性 |
| 推理复现 | 列顺序、预处理对象、模型版本、输出含义、一个端到端样例以及缺列或缺测时的处理 |
| 结论边界 | 哪些是本地复算，哪些是历史产物，哪些是下一批数据才能验证的假设 |

从第一周的成绩表到最后的站点评分，贯穿始终的是三个动作。**先把对象对齐，再限定可见信息，最后把指标还原成计数和代价。** 第一项能找出邻居画错和表格错位，第二项能找出全表填补与测试集早停，第三项能看见高准确率背后的漏报和被排除的站点。

[回到实验导航](#labs) · [返回课程目录](../README.md) · [下一篇　文本表示与神经网络](../part-02/README.md)
