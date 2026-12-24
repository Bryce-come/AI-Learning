# 第六篇 · 数据说明

[返回正文](../README.md) · [实验手册](../exercises.ipynb)

棋局、家政、图文特征、对话和电影记录均为课堂任务的缩小样例。表格与图表来自第一篇房价数据的前 8 行。实验在本地验证控制逻辑与数据通路，不发通知、不下订单，也不调用在线模型。

| 文件 | 来源、字段与核对方法 |
| --- | --- |
| [pairs.csv](pairs.csv) | 3 对虚拟图文。i1…i3 与 t1…t3 分别为人工设定的图像和文本特征，图像 ID 不指向真实照片。 |
| [homes.csv](homes.csv) | 取第一篇 California Housing 前 8 行。code 为 A 到 H，HouseAge 与 PRICE 沿用原始数值，PRICE 单位为十万美元。 |
| [homes.xlsx](homes.xlsx) | 与 CSV 相同，第一张 info 为说明，第二张 homes 才是数据。 |
| [homes.png](homes.png) | 按 code 展示的 PRICE 柱状图。包含数字标注，不含房龄。 |
| [utterances.csv](utterances.csv) | 6 行意图与话术。输入语料不能充当独立评估集。 |
| [movies.csv](movies.csv) | 7 部虚构电影，两个离散内容属性。G 在训练期没有观看记录。 |
| [events.csv](events.csv) | 16 个事件，day 为相对日期，rating 为 1～5 的正反馈强度。重复观看在建模前去重。 |

表格来源见[第一篇数据说明](../../part-01/data/README.md)。若替换图表，请同时更新实验中的值和人工转写。上传处理练习仅面向随附文件，生产系统还需配置文件大小、资源消耗和访问权限。
