# 第一篇 · 实验数据

[返回正文](../README.md)　|　[打开实验手册](../exercises.ipynb)

这些 CSV 是正文采用的数据快照。预测结果需要与表中记录逐一对照，请保留列名、行顺序和原始数值精度。中文表格可用 `pandas.read_csv` 直接读取。

| 数据 | 行数 | 用途和来源 | 实验 |
| --- | ---: | --- | --- |
| [sample_data.csv](sample_data.csv) | 210 | 模拟员工。200 个模拟 ID 加 10 条副本，再注入缺失和异常 | 04 |
| [cleaned_data.csv](cleaned_data.csv) | 204 | 上表第一次清洗的教学结果。仍有冲突和非法值，供核查 | 04 |
| [knn_student_pass.csv](knn_student_pass.csv) | 40 | 学生通过预测练习。学生编号只用于回查近邻，标签是最终是否通过 | 05、08、11 |
| [california_housing.csv](california_housing.csv) | 20,640 | California Housing 的八列特征和区域价格中位数 `PRICE`，单位为十万美元 | 07、13 |
| [iris.csv](iris.csv) | 150 | Iris 四项测量值，标签编号和名称都要从模型输入中移除 | 09 |
| [kmeans_mall_customers.csv](kmeans_mall_customers.csv) | 40 | 商场分群练习。年消费按千元，月到店按次数，客户编号不参与聚类 | 10 |
| [imbalanced_dataset.csv](imbalanced_dataset.csv) | 1,000 | `sklearn.datasets.make_classification` 生成的模拟二分类样本，940 个负例、60 个正例 | 14 |

## 数据来源与复现说明

- 员工、学生、客户和不平衡分类示例来自课程练习。员工姓名为按编号生成的占位符，学生和客户仅使用教学编号。它们用于演示算法行为，不能据此推断真实总体的规律。
- 加州房价表来自 scikit-learn 的 `fetch_california_housing` 数据集，基于 1990 年人口普查的区域汇总数据。相关文献为 R. Kelley Pace 与 Ronald Barry 的 *Sparse Spatial Autoregressions*，1997 年。
- 鸢尾花表来自 scikit-learn 的 `load_iris` 数据集，保留四项厘米测量值、`target` 和 `target_name`。相关文献为 R. A. Fisher 的 *The Use of Multiple Measurements in Taxonomic Problems*。
- 不平衡分类表用 10 个特征，其中 5 个有效特征、0 个冗余特征，每类一个簇，`weights=[0.95, 0.05]`，`random_state=42`。生成参数与实际类别数量应分别核对。
- [实验 15](../README.md#projects)使用历史测试结果的四格计数，只能复核该决策点的指标。仓库不提供逐笔交易记录、模型文件或原始预测明细。
- 其他实验直接在代码中构造小表或模拟样本。手算、图表和模型验证使用的单位与拆分方式见各实验。
