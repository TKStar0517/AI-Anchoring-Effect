# 参考资料与来源

本项目为独立课程计算实验，没有复用外部代码仓库、真人数据或API响应。程序由ChatGPT辅助生成与独立检查，由韦博仁在Windows环境完成正式运行与核查。数据由固定随机种子的二项抽样产生。

## 理论文献（APA 7）

Tversky, A., & Kahneman, D. (1974). Judgment under uncertainty: Heuristics and biases. *Science, 185*(4157), 1124–1131. https://doi.org/10.1126/science.185.4157.1124

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1–3. https://doi.org/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2

第一篇提供锚定与调整的心理学概念背景；第二篇为概率预测误差评分的来源。两篇文献不提供本项目的模拟认知模型系数，也不是本项目的复现目标。本文的 log-odds 认知模型为课程实验的操作化示范，参数人为设定，不是已有实证拟合值。

## 计算方法
使用课程中的贝叶斯公式、条件独立观测、似然比、先验与后验概率；通过二项分布精确枚举对照蒙特卡洛结果。方法公式及代码入口见根README。官方 NumPy 文档：https://numpy.org/doc/stable/ ；Matplotlib：https://matplotlib.org/stable/ 。
