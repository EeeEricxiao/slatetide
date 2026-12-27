# SlateTide

**输入一张 3 × n 的打分表，输出三件互不重复的商品。** 你可以控制整页推荐的随机程度，计算每个位置的曝光概率，把梯度传回神经网络，再用历史日志检验推荐效果。

[打开中文实验室](https://eeeericxiao.github.io/slatetide/?lang=zh) · [English](README.md) · [Python 示例](examples) · [C 与 C++](native) · [完整实验](study) · [安装包](https://github.com/EeeEricxiao/slatetide/releases/latest)

[![Verify](https://github.com/EeeEricxiao/slatetide/actions/workflows/ci.yml/badge.svg)](https://github.com/EeeEricxiao/slatetide/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/code-MIT-3157da)](LICENSE)

[![六件商品流向三个位置，可以编辑打分、改变偏离预算和重新抽样](study/figures/lab-zh.png)](https://eeeericxiao.github.io/slatetide/?lang=zh)

先把偏离预算从 0 调到 3。每个位置的平均分从 **67.61 提高到 78.42**。因为保留了 5% 的均匀探索，120 种合法组合都有机会出现，其中 43 种会分到额外概率。图中三件商品按指定顺序一起出现的概率是 **6.61%**。如果直接把三个位置的概率相乘，会得到 **8.68%**。

[实验室](https://eeeericxiao.github.io/slatetide/?lang=zh#lab)用 WebAssembly 运行同一个 C 求解器，浏览器本地也能运行训练好的打分模型。你可以编辑分数、切换三个真实商品目录、导出 CSV，或在模拟实验里改变同页商品之间的影响。[下载单文件离线版](https://github.com/EeeEricxiao/slatetide/releases/latest/download/slatetide.html)后直接打开即可，无需服务器和 API 密钥。

## 开始使用

使用标准版 CPython 3.11 至 3.14 和 NumPy。从[发布页](https://github.com/EeeEricxiao/slatetide/releases/latest)下载对应平台的 `.whl`，运行 `python -m pip install 文件路径.whl`。也可以用 C11 编译器和 Python 开发头文件从源码安装。

```sh
git clone https://github.com/EeeEricxiao/slatetide.git
cd slatetide
python -m pip install .
slatetide solve examples/posters.csv --budget 3 --draws 2 --seed 73
```

```python
import numpy as np
from slatetide import allocate, solve

scores = np.array(
    [[84, 75, 71, 62, 53, 45], [68, 48, 87, 60, 79, 61], [67, 80, 51, 74, 63, 89]]
)
p = solve(scores, budget=3, floor=0.05)
print(p.objective / 3)  # 每个位置的期望分数
print(p.marginals[:, 0])  # 商品 0 在各位置的概率
print(p.ratio([0, 2, 5]) / p.slates)  # 整页联合概率
pages = p.sample(100, rng=73)
assert (np.diff(np.sort(pages, axis=1), axis=1) > 0).all()

# 让 Echo 和 Fold 两件商品合计获得至少 30% 的预期展示位置
q = allocate(scores, 3, credit=[0, 0, 0, 1, 1, 0], minimum=0.30)
print(q.credit, q.score, q.gap)  # 0.30、78.3732、约 3e-8
```

输入可以带任意批次维度，形状为 `(..., 3, n)`。`allocate` 支持按场景加权，也支持给不同位置分配不同的曝光权重。示例中两件商品的合计曝光比例从 27.58% 提至 30%，每个位置的平均分只降低了约 0.0421。`gap` 衡量距离该曝光要求下的最优值还有多远。[混合策略与最优性检查](study/allocation.md)

需要训练时，在源码目录安装 `python -m pip install ".[learn]"`。下面的例子让各个商品的曝光量尽可能接近，梯度通过曝光概率回传。支持 CPU 上的 float32 和 float64 一阶梯度。[完整神经网络训练示例](examples/torch_layer.py)

```python
import torch
from slatetide.torch import exposure

x = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
m = exposure(x, budget=3)
loss = (m.sum(dim=0) - 0.5).square().mean()
loss.backward()
assert torch.isfinite(x.grad).all()
```

## 怎样处理数十亿种组合

对 $M=n(n-1)(n-2)$ 种有序组合，求解器在 $q_a\ge f/M$ 和 $M\sum_a q_a^2-1\le B$ 的约束下最大化整页期望分数。假设记录策略均匀且不放回，整页重要性权重的二阶矩至多为 $1+B$。当预算为 3 时，其倒数至少为 25%。权重峰值和有限样本中的有效样本比例仍可能相差很大。

| 操作 | 实现 |
| --- | --- |
| 求解 | 对候选商品排序，维护可用前缀的统计量，排除两个已选商品。每次扫描耗时 $O(n^2)$，额外空间 $O(n)$。 |
| 反向传播 | 去掉常数方向和径向分量，直接算出分数的梯度，无需展开雅可比矩阵。 |
| 抽样 | 依次对三个位置做条件逆变换抽样。原生 C 接口复用求解结果时，每次抽样耗时 $O(n)$，查询单个组合的概率耗时 $O(1)$。 |
| 比较 | 两次按排名扫描配合线段树，以 $O(n^2\log n)$ 的时间计算两个策略的联合密度比平方距离，用来评估同页干扰。 |

**2,048 件商品对应 8,577,355,776 种有序组合。** C 接口单个求解计划的工作区为 **400 KiB**，不含输入、输出和进程开销。用一台 Core Ultra 9 275HX 笔记本，预算设为 3，256 件商品时单线程求解的中位耗时为 **9.606 毫秒**。相对 C 全量枚举，逐次配对的加速比中位数为 **9.77 倍**，同时运行 GPU 训练任务时为 **10.20 倍**。只有 16 件商品时，两轮都是枚举更快。

[计时方法和原始数据](study/benchmark) · [推导](study/method.md) · [浮点边界与修复](study/numerics.md) · [C 接口](native/README.md)

## 个性化真的有帮助吗

项目使用 [Open Bandit Dataset](study/DATA.md) 的三个随机推荐活动。先固定评估方案，开发阶段比较 39 组候选配置，再用最后两天的 **740,601 次展示**评估。神经模型按自身预测给个性化策略打了更高分，留出日志没能证实它优于只使用商品和位置的平滑基线。

![五档预算下的模型预测和按时间块配对评估的点击差](study/figures/replay-zh.svg)

主比较预先固定在预算 3。神经模型相对平滑基线的单位置估计为**每万次展示少 0.762 次点击**，按 30 分钟时间块重采样的区间是 **[−2.225, +0.699]**。与均匀随机相比，神经模型则多 6.478 次点击。只看后一个对照，容易高估个性化的贡献。

原始文件给出了单位置展示概率，没有明确的页面编号。只改变一个位置和整页一起替换，可能得到不同结果。[同页干扰实验](https://eeeericxiao.github.io/slatetide/?lang=zh#limits)构造了两种情形，它们按单个商品和位置统计的点击均值完全相同，整页效果的方向却相反。因此，用时间戳拼出的候选页面只用于敏感性分析，不能据此声称有线上收益。

* [完整报告](study/README.md) · [评估设计](study/design.md) · [参数锁定记录](study/lock.md) · [明细表](study/estimates)
* [复现指南](study/reproduce.md) · [独立 NumPy 枚举](experiments/oracle.py) · [浏览器核对结果](study/wasm.json)

## 无需下载原始日志的验证

```sh
python -m pip install pytest
python -m pytest -q
python -m experiments.report --check
python -m tools.figures --check
python -m tools.site
```

在已安装本包的 Git 源码目录执行以上命令，可以检查代码、聚合统计、双语图表和离线页面。没有安装 PyTorch 时会跳过对应测试。[复现指南](study/reproduce.md)另有原始日志回放和重新训练步骤。

**适用范围**为固定三个位置、共享候选目录和可加的位置分数。原生接口最多接受 32,768 件商品，大目录仍有二次扫描开销。分数并列或有效组合集合改变时，梯度使用文档约定的处理方式。求解器只优化当次决策。

**授权**方面，代码使用 [MIT](LICENSE)。权重和实证结果由 ZOZO, Inc. 发布的 Open Bandit Dataset 加工得到，保留 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名与来源说明。仓库不分发原始展示记录。[数据来源、加工过程与引用](study/DATA.md)
