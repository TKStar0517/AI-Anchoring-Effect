# 结果阅读指南

全部结果来自贝叶斯计算模拟。正式结果保留韦博仁在Windows + VS Code本机运行生成的原始输出、四张图及日志。

- figure1_anchoring_gap.png：主对照，n=6时三种模型的锚定差距分别为25.15、0、41.58个百分点（pp）。
- figure2_evidence_strength.png：证据量增大后的锚定差距变化。
- figure3_accuracy.png：Brier概率预测误差与相对客观后验的平均绝对偏差。
- figure4_sensitivity.png：参数敏感性（精确枚举）。
- model_summary.csv：各证据量与模型的统计汇总；simulated_tasks.csv和model_outputs.csv：原始模拟任务及模型判断。
- reliability_checks.csv、seed_repeats.csv及运行日志：计算可靠性核查。

模型名称：cognitive=模拟认知，neutral_AI=客观先验AI，anchored_AI=锚定先验AI。参数、统计公式和结论边界见根README。

run_manifest.json记录Windows正式运行的代码、参数与结果文件哈希。程序测试日志.txt、正式运行日志.txt和提交核查.txt为本机运行记录；正式运行日志中的本机绝对路径仅作隐私处理，不影响其余内容。独立重跑核查.txt为初始Linux独立同环境核查，最终打包核查.txt为本次打包的独立复核，均与Windows正式结果来源区分。投稿摘要.md为实际结果摘要。
