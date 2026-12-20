# Axiom · 面向质量与成本联合优化的多智能体协作架构动态路由

**Cost-Aware Routing for Multi-Agent Collaboration**

给定一次任务规划，何时值得增加调研或独立复审？本仓库提供四种协作架构的评测程序、逐任务数值记录、路由算法和离线复现实验。模型调用与工具执行基于独立的 [Axiom 运行时 v1.0.0](https://github.com/stellar888999-arch/Axiom/tree/v1.0.0)。

## 两步复算核心结果

使用 Python 3.12 和已激活的虚拟环境，在仓库根目录运行。核心复算只需要 NumPy，无需模型密钥、原始题库或 Axiom 服务。

```bash
python -m pip install "numpy>=1.26,<3"
python -B run.py --core
```

程序将重训路由器，按模型用量核对 298 条费用，复算分组交叉验证、消融实验和留出集结果，再将 `reproduced/` 中的 17 份输出逐项与 [参考结果](results/) 比对。比较容差见 [run.py](run.py)。测试机器上核心复算约 2 秒。

若要加入神经网络基线并生成图表，执行以下命令。完整复算增加十次固定划分的网络初始化，共检查 18 份结果。绘制中文标签需要微软雅黑、黑体或 Noto Sans CJK SC。

```bash
python -m pip install -r requirements.txt
python -B run.py
python -B code/figures.py
```

## 从一次计划到一次决策

| 配置 | 执行顺序 |
| --- | --- |
| C0 | 直接执行 |
| C1 | 调研 → 执行 |
| C2 | 执行 → 复审，必要时修正 |
| C3 | 调研 → 执行 → 复审，必要时修正 |

R0 为单 Pro 参照，不参加四选一路由。按任务类型估计架构通过率。对标准化计划特征提取第一主成分，在对数执行费上拟合带独立架构截距的共享斜率岭回归，用留一误差选择正则化强度。按残差方差修正期望费用后，加回已知规划费。

路由器在四种架构中最大化预测效用 $\widehat Q_j - \lambda\widehat C_j/s_0$。成本偏好 $\lambda$ 由使用者给定，$s_0$ 是训练折四架构总费用的中位数。选定架构后，评测使用该架构的实测成败与费用。

![规划、估计和路由决策](figures/fig1_framework.svg)

## 怎样核对报告中的数字

主实验包含 25 道 HLE-Diamond 推理题与 25 个 AppWorld Test-Challenge 场景。对同一批执行记录按任务分组做 20 次五折划分，种子 42–61。每次训练折内重新计算标准化参数、主成分、费用尺度和路由模型。20 次划分衡量划分敏感性，模型执行记录没有重复采集 20 次。

| 可检验的结论 | 复算位置 |
| --- | --- |
| 当 λ = 0.25，结构化路由平均通过率 40.3%，50 题平均总费用 3.4666 美元。固定 C2 为 40.0% 和 6.8059 美元。按两者总费用比计算节省 49.1% | [cv50.csv](results/cv50.csv) 中筛选 `track=all`、`lambda_value=0.25`，比较 `struct-lognormal` 与 `C2` |
| 当 λ = 1，保持各架构使用次数不变，结构化路由相对随机分配的平均效用增加 0.02140，20 次划分中 19 次占优 | [paired.csv](results/paired.csv) 与 [random.csv](results/random.csv) |
| 引入任务复杂度降低了两类任务的费用预测误差，但七档等权平均效用比去掉复杂度低 0.00228 | [mae.csv](results/mae.csv) 与 [aggregate.csv](results/aggregate.csv) |
| 冻结模型后，在另外 12 道 HLE 题上，λ = 1 时类别规则通过 3 题，动态路由通过 7 题，固定 C2 通过 8 题 | [逐题选择](results/heldout-lambda1.csv) 与 [改判敏感性](results/sensitivity.json) |

![折外质量、费用与两种配对对照](figures/fig2_results.png)

49.1% 的节省对应特定的偏好与基线，其中大部分来自跨类型选择。独立留出仅覆盖推理任务。小样本与单次执行使结论受任务组成、模型波动和判分口径影响。

## 代码和数据

- [路由求解器](code/router.py) 实现主成分投影、留一选参、费用预测及四架构决策。[复算程序](code/reproduce.py) 执行配对比较和费用核验。[MLP](code/mlp.py) 用相同初值比较不同训练损失。
- [观测表](data/observations.csv) 含主实验 250 条记录。[任务特征](data/tasks.json) 和 [留出特征](data/heldout.json) 的四列均按 C0、C1、C2、C3 排列。金额为美元，字段名标有 `cent` 的金额为美分。
- [用量记录](data/token_usage.csv) 与 [计价和选题口径](data/provenance.json) 支持按输入、缓存命中和输出分项复算。费率按实验冻结，单位为每 Token 十亿分之一美元，所得为模型调用估算费。实际充值账单不参与评测。
- [额外复审记录](data/reviews.json) 包含 17 题触发的 32 次修正。[逐次决策](results/actions.csv) 可追踪每道题在各划分和权重下的选择。
- [原始评测入口](experiments/) 展示模型调用与隔离评测流程，另需 Axiom、第三方数据和凭据。离线程序采用已保存的判分，不能重新裁定答案。

## 来源与引用

[HLE-Diamond 数据卡](https://huggingface.co/datasets/cais/hle-diamond) · [Humanity’s Last Exam](https://arxiv.org/abs/2501.14249) · [AppWorld 论文](https://aclanthology.org/2024.acl-long.850/) · [AppWorld 项目](https://github.com/StonyBrookNLP/appworld)

发布内容限于本项目代码、记录、统计特征与定位任务的元数据。原始题面、参考答案、模型回答和 AppWorld 数据库均未收录。基准数据请从各自官方渠道获取并遵守其使用说明。源代码采用 [MIT 许可证](LICENSE)，第三方资源的条款由各自提供方确定。引用本版本时可使用 [CITATION.cff](CITATION.cff)。
