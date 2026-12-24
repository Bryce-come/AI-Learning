# 第八篇 · 数据说明

[返回正文](../README.md) · [实验手册](../exercises.ipynb)

实录只保留混淆计数、电站分区计数与汇总值。风险特征、日期序列及两站功率数据为专门生成的教学样本。训练和引擎验算是真实执行的缩小实验。所有分类与分数仅用于程序验收。

| 文件 | 来源、字段与核对方法 |
| --- | --- |
| [audit.csv](audit.csv) | 原项目测试集与预测文件核对后的四格计数。actual 为真值，predicted 为保存的硬标签，n 为条数。 |
| [risk.csv](risk.csv) | 1500 条合成二分类记录。sklearn make_classification，6 个特征、4 个有效维度、权重 0.92/0.08、class_sep=1.25、random_state=25。y 为 0/1。 |
| [series.csv](series.csv) | 270 行虚拟工作日，非交易所日历。pct 为百分数数值，volume 为生成的相对数量。正弦项叠加噪声，种子 26。 |
| [stations.csv](stations.csv) | 原项目两个分片的按站计数，去除站名、地点及业务标识。site 仅为按样本量排序后的序号，train 在 2024-12-01 前，test 从当日起。 |
| [archive.csv](archive.csv) | 原指标表一行汇总，记录正分数量和均分、负分数量与单个负分值。不能与 stations 逐行关联。 |
| [solar.csv](solar.csv) | 虚构的 P、Q 两站，11 天各 96 条记录。ts 为本地时间，capacity 与 power 使用相同演示功率单位，radiation 为模拟辐照。 |

结课两题用代码内的小型矩阵与分词文本。不要把合成样本的模型成绩与实录拼成前后对照。替换时先冻结字段顺序、时间口径、数据版本与可发布范围。
