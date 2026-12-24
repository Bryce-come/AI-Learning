# 第七篇 · 数据说明

[返回正文](../README.md) · [实验手册](../exercises.ipynb)

MNIST 采用课堂原始 IDX 文件的固定小切片。实录表保留第二次课堂结果，复现实验重新训练小模型。计时使用 CPU。服务测试走进程内 HTTP 与模拟上游，默认不联网、不启动端口。

| 文件 | 来源、字段与核对方法 |
| --- | --- |
| [mnist_small.npz](mnist_small.npz) | 课程 MNIST 手写数字。依照原始顺序取训练集前 1200 个、独立测试集前 300 个，train_x、test_x 为 uint8 的 28×28 灰度图，train_y、test_y 为 0 到 9 标签。 |
| [pruning.csv](pruning.csv) | 课堂第二次剪枝记录，依次为原始、逐层非结构化、全局、渐进式。accuracy_pct 与 sparsity_pct 为百分数。size_mb 沿用原表名称，原代码以 1024² 换算。latency_ms 为原记录毫秒。 |

MNIST 数据由 Yann LeCun、Corinna Cortes 和 Christopher J. C. Burges 整理。小切片仅用于本教学实验。它不保留完整训练分布，不要当作标准测试集成绩。第 23 章用固定种子的随机张量验证导出，不使用数字分类准确率评价引擎。
